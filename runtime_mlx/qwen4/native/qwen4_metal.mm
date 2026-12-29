#import "qwen4_metal.h"
#include <dispatch/dispatch.h>
#include <errno.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

static bool q4_pread_exact(int fd, uint8_t *dst, size_t nbytes, uint64_t offset) {
    size_t done = 0;
    while (done < nbytes) {
        ssize_t got = ::pread(fd, dst + done, nbytes - done, (off_t)(offset + done));
        if (got > 0) {
            done += (size_t)got;
        } else if (got < 0 && errno == EINTR) {
            continue;
        } else {
            return false;
        }
    }
    return true;
}

struct Q4SplitPlanCounts {
    uint32_t cnt[12] = {0};
    uint32_t n_sub = 0;
};

struct Q4SplitSlotItem {
    uint8_t slot;
    uint8_t gfid;
    uint8_t dfid;
    uint16_t weid;
};

static Q4SplitPlanCounts q4_build_f456_plan_cpu(
    const Q4SplitSlotItem *items,
    uint32_t n_items,
    uint8_t *meta_base,
    size_t plan_off,
    size_t sub_slots_off,
    size_t sub_eids_off
) {
    Q4SplitPlanCounts res{};
    res.n_sub = n_items;
    if (n_items == 0u) return res;
    uint32_t *sub_slots = (uint32_t *)(meta_base + sub_slots_off);
    uint32_t *sub_eids = (uint32_t *)(meta_base + sub_eids_off);

    struct Group {
        uint16_t weid;
        uint8_t gfid;
        uint8_t dfid;
        uint8_t cnt;
        uint8_t slots[8];
    };
    Group groups[64];
    uint32_t n_groups = 0u;
    int16_t weid_to_grp[256];
    std::memset(weid_to_grp, -1, sizeof(weid_to_grp));

    for (uint32_t i = 0u; i < n_items; ++i) {
        const auto &it = items[i];
        sub_slots[i] = it.slot;
        sub_eids[i] = it.weid;
        int16_t gi = weid_to_grp[it.weid];
        if (gi < 0) {
            gi = (int16_t)(n_groups++);
            weid_to_grp[it.weid] = gi;
            groups[gi].weid = it.weid;
            groups[gi].gfid = it.gfid;
            groups[gi].dfid = it.dfid;
            groups[gi].cnt = 0u;
        }
        groups[gi].slots[groups[gi].cnt++] = it.slot;
    }

    for (uint32_t gi = 0u; gi < n_groups; ++gi) {
        const auto &g = groups[gi];
        uint32_t pos = 0u;
        uint32_t rem = g.cnt;
        while (rem > 0u) {
            const uint32_t c = (rem >= 4u) ? 4u : rem;
            uint32_t pk = 0u;
            for (uint32_t j = 0u; j < c; ++j) {
                pk |= ((uint32_t)g.slots[pos + j] << (j * 8u));
            }
            if (g.gfid >= 4u && g.gfid <= 6u) {
                const uint32_t fb = (uint32_t)(g.gfid - 4u);
                const uint32_t kb = (c == 1u) ? fb : (6u + fb);
                uint32_t *dst = (uint32_t *)(meta_base + plan_off + (size_t)kb * 1024u + (size_t)res.cnt[kb] * 16u);
                dst[0] = g.weid;
                dst[1] = c;
                dst[2] = pk;
                dst[3] = 0u;
                res.cnt[kb]++;
            }
            if (g.dfid >= 4u && g.dfid <= 6u) {
                const uint32_t fb = 3u + (uint32_t)(g.dfid - 4u);
                const uint32_t kb = (c == 1u) ? fb : (6u + fb);
                uint32_t *dst = (uint32_t *)(meta_base + plan_off + (size_t)kb * 1024u + (size_t)res.cnt[kb] * 16u);
                dst[0] = g.weid;
                dst[1] = c;
                dst[2] = pk;
                dst[3] = 0u;
                res.cnt[kb]++;
            }
            pos += c;
            rem -= c;
        }
    }
    return res;
}

struct Q4ColdReadReq {
    int32_t fd;
    const uint8_t *mm_ptr; /* non-null -> memcpy, null -> pread(fd, off) */
    uint64_t file_off;
    uint8_t *dst;
    uint32_t nbytes;
};

static bool q4_read_cold_parallel(Q4ColdReadReq *reqs, uint32_t n_reqs) {
    if (n_reqs == 0u) return true;
    if (n_reqs == 1u) {
        const auto &r = reqs[0];
        if (r.mm_ptr != nullptr) {
            std::memcpy(r.dst, r.mm_ptr, r.nbytes);
            return true;
        }
        return q4_pread_exact(r.fd, r.dst, r.nbytes, r.file_off);
    }
    std::sort(reqs, reqs + n_reqs, [](const Q4ColdReadReq &a, const Q4ColdReadReq &b) {
        if (a.fd != b.fd) return a.fd < b.fd;
        return a.file_off < b.file_off;
    });
    __block bool all_ok = true;
    dispatch_apply((size_t)n_reqs, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t idx) {
        const auto &r = reqs[idx];
        if (r.mm_ptr != nullptr) {
            std::memcpy(r.dst, r.mm_ptr, r.nbytes);
        } else {
            if (!q4_pread_exact(r.fd, r.dst, r.nbytes, r.file_off)) {
                all_ok = false;
            }
        }
    });
    return all_ok;
}

struct Q4BoundSplitLayer {
    bool is_split = false;
    bool has_dyn_pool = false;
    uint32_t gu_f456_mask = 0;
    uint32_t dn_f456_mask = 0;
    LamqBufRef gu_luts[7];
    LamqBufRef dn_luts[7];
    uint8_t gu_fid[256] = {0};
    uint8_t dn_fid[256] = {0};
    int32_t hot_id_map[256];
    /* Permanent hot slab (!has_dyn_pool) */
    LamqBufRef hot_gu_codes{nil, 0, 0}, hot_gu_scales{nil, 0, 0}, hot_gu_coff{nil, 0, 0}, hot_gu_soff{nil, 0, 0};
    LamqBufRef hot_dn_codes{nil, 0, 0}, hot_dn_scales{nil, 0, 0}, hot_dn_coff{nil, 0, 0}, hot_dn_soff{nil, 0, 0};
    LamqBufRef hot_sign_bits{nil, 0, 0}, hot_sign_offs{nil, 0, 0};
    /* Unified dynamic GPU pool (has_dyn_pool) */
    LamqBufRef pool_words{nil, 0, 0};
    LamqBufRef pool_gu_coff{nil, 0, 0}, pool_gu_soff{nil, 0, 0};
    LamqBufRef pool_dn_coff{nil, 0, 0}, pool_dn_soff{nil, 0, 0};
    LamqBufRef pool_sign_off{nil, 0, 0};
    uint8_t *pool_u8 = nullptr;
    uint32_t *pool_gu_coff_p = nullptr;
    uint32_t *pool_gu_soff_p = nullptr;
    uint32_t *pool_dn_coff_p = nullptr;
    uint32_t *pool_dn_soff_p = nullptr;
    uint32_t *pool_sign_off_p = nullptr;
    uint32_t n_slots = 0;
    uint32_t n_buckets = 0;
    std::vector<uint32_t> bucket_starts;
    std::vector<uint64_t> slot_byte_off;
    int32_t min_bucket[256];
    int32_t resident_slot[256];
    std::vector<int32_t> slot_experts;
    std::vector<int64_t> slot_ticks;
    int64_t tick = 0;
    int64_t hits = 0;
    int64_t misses = 0;
    int64_t evictions = 0;
    int32_t resident_count = 0;
    /* Cold blob backing */
    int32_t cold_fd = -1;
    int32_t cold_dir_fd = -1;
    int32_t cold_ubc_fd = -1;
    uint64_t ubc_mask[4] = {0, 0, 0, 0};
    const uint8_t *cold_mm_base = nullptr;
    uint64_t cold_mm_len = 0;
    uint64_t cold_file_off[256] = {0};
    uint32_t cold_nbytes[256] = {0};
    uint32_t cold_layout[256 * 5] = {0};

    int32_t select_fd(uint32_t eid, bool use_dual) const {
        if (use_dual && cold_dir_fd >= 0 && cold_ubc_fd >= 0) {
            const bool in_ubc = ((ubc_mask[eid >> 6u] >> (eid & 63u)) & 1ULL) != 0ULL;
            return in_ubc ? cold_ubc_fd : cold_dir_fd;
        }
        return cold_fd;
    }

    int32_t acquire_slot(int32_t b0, const uint8_t *pinned) const {
        const uint32_t start = bucket_starts[(size_t)b0];
        for (uint32_t s = start; s < n_slots; ++s) {
            if (!pinned[s] && slot_experts[s] < 0) return (int32_t)s;
        }
        int32_t best_s = -1;
        int64_t best_t = (1LL << 62);
        for (uint32_t s = start; s < n_slots; ++s) {
            if (pinned[s]) continue;
            if (slot_ticks[s] < best_t) {
                best_t = slot_ticks[s];
                best_s = (int32_t)s;
            }
        }
        return best_s;
    }

    void patch_slot_offset(uint32_t eid, int32_t slot) {
        const uint64_t base = slot_byte_off[(size_t)slot];
        const uint32_t *lay = cold_layout + (size_t)eid * 5u;
        pool_gu_coff_p[eid] = (uint32_t)((base + lay[0]) >> 2u);
        pool_gu_soff_p[eid] = (uint32_t)((base + lay[1]) >> 1u);
        pool_dn_coff_p[eid] = (uint32_t)((base + lay[2]) >> 2u);
        pool_dn_soff_p[eid] = (uint32_t)((base + lay[3]) >> 1u);
        pool_sign_off_p[eid] = (uint32_t)((base + lay[4]) >> 2u);
    }
};

struct Q4Dims {
    uint32_t a, b, c, d;
};

struct Q4GdnCfg {
    uint32_t T;
    uint32_t flags;
    uint32_t write_off;
    uint32_t n_pending;
    uint32_t pend[4];
};

static inline Q4GdnCfg q4_make_gdn_cfg(
    uint32_t T, uint32_t flags, uint32_t write_off, uint32_t n_pending, const uint8_t *pend_slots
) {
    Q4GdnCfg c{};
    c.T = T;
    c.flags = flags;
    c.write_off = write_off;
    c.n_pending = n_pending;
    if (pend_slots) {
        for (uint32_t i = 0u; i < n_pending && i < 16u; ++i) {
            c.pend[i >> 2u] |= ((uint32_t)pend_slots[i] << ((i & 3u) * 8u));
        }
    }
    return c;
}

// Capture actual command-stream timestamps. Never add a submission, wait or
// synthetic forward. The heap is created lazily and reused after the normal wait.
struct Q4ForwardTimer {
    Q4ForwardProfile *out = nullptr;
    __unsafe_unretained id<NSObject> heap = nil;

    void begin(LamqMtl4Pass &pass, id<NSObject> __strong &storage, Q4ForwardProfile *profile) {
        if (!profile || !pass.use_mtl4) return;
        if (@available(macOS 26.0, *)) {
            auto device = pass.ctx->device;
            if (!storage) {
                auto desc = [MTL4CounterHeapDescriptor new];
                desc.type = MTL4CounterHeapTypeTimestamp;
                desc.count = 1024;
                storage = [device newCounterHeapWithDescriptor:desc error:nullptr];
            }
            if (!storage) return;
            heap = storage;
            out = profile;
            out->frequency = [device queryTimestampFrequency];
            out->count = 0;
            mark(pass, "start");
        }
    }

    void mark(LamqMtl4Pass &pass, const char *stage, bool detail = false) {
        if (!out || (detail && !out->detailed) || out->count >= 1024u) return;
        if (@available(macOS 26.0, *)) {
            const uint32_t i = out->count++;
            out->stamps[i].stage = stage;
            [(id<MTL4ComputeCommandEncoder>)pass.enc4_obj
                writeTimestampWithGranularity:MTL4TimestampGranularityPrecise
                intoHeap:(id<MTL4CounterHeap>)heap atIndex:i];
        }
    }

    void resolve() {
        if (!out) return;
        if (@available(macOS 26.0, *)) {
            NSData *data = [(id<MTL4CounterHeap>)heap resolveCounterRange:NSMakeRange(0, out->count)];
            if (data.length != out->count * sizeof(MTL4TimestampHeapEntry)) { out->count = 0; return; }
            const auto *entries = (const MTL4TimestampHeapEntry *)data.bytes;
            uint64_t last = entries[0].timestamp;
            for (uint32_t i = 1; i < out->count; ++i) {
                // Back-to-back timestamps around an empty stage can arrive a few
                // ticks out of order. Charge it zero without moving time backwards.
                const uint64_t tick = entries[i].timestamp;
                if (!last || !tick || (tick < last && last - tick > out->frequency / 1000000u)) {
                    out->count = 0;
                    return;
                }
                const uint64_t end = std::max(last, tick);
                out->stamps[i].ticks = end - last;
                last = end;
            }
        }
    }
};

struct Q4BoundLinear {
    int32_t kind = Q4_LIN_NONE;
    uint32_t M = 0, K = 0, aux = 0;
    LamqBufRef w0{nil, 0, 0};
    LamqBufRef w1{nil, 0, 0};
    LamqBufRef w2{nil, 0, 0};
    LamqBufRef w3{nil, 0, 0};
};

struct Q4BoundHC {
    LamqBufRef hc_norm{nil, 0, 0};
    Q4BoundLinear dn;
    Q4BoundLinear up;
    uint32_t down_m = 0;
    uint32_t use_combine = 0;
    int32_t separate_inject = 0;
    LamqBufRef block_inject{nil, 0, 0};
};

struct Q4BoundMoESide {
    LamqBufRef codes{nil, 0, 0};
    LamqBufRef scales{nil, 0, 0};
    LamqBufRef exp_fid{nil, 0, 0};
    LamqBufRef kern_fid{nil, 0, 0};
    LamqBufRef exp_code_off{nil, 0, 0};
    LamqBufRef exp_scale_off{nil, 0, 0};
    LamqBufRef luts[7];
    uint32_t m_rows = 0, n_cols = 0;
    uint32_t sg_t1 = 32, ntg_t1 = 160;
    uint32_t sg_grp = 16, ntg_grp = 160;
    uint32_t plan_cap = 64;
    uint32_t f456_mask = 0;
    id<MTLComputePipelineState> pso_t1 = nil;
    id<MTLComputePipelineState> pso_grp = nil;
    id<MTLComputePipelineState> pso_plan = nil;
};

// Decode-only copy of complete QSA groups. Rollback can overwrite the last
// group even when the new end position equals the previous end position.
struct Q4ScreenKeys {
    id<MTLBuffer> buf = nil;
    uint64_t source = 0;
    uint32_t capacity = 0;
    uint32_t valid = 0;

    void invalidate(uint32_t pos) { valid = std::min(valid, pos / 4u); }

    bool prepare(LamqMetalContext *ctx, const LamqBufRef &keys, uint32_t n) {
        const uint64_t address = keys.buf.gpuAddress + keys.offset;
        if (source != address) {
            source = address;
            valid = 0;
        }
        if (capacity < n) {
            // Allow short continuations at a power-of-two prompt length.
            const uint32_t cap = std::min((n + 64u + 1023u) & ~1023u, 131072u);
            auto next = [ctx->device newBufferWithLength:(NSUInteger)cap * 136u options:MTLResourceStorageModeShared];
            if (!next) return false;
            ctx->remove_resident_dynamic(buf);
            buf = next;
            capacity = cap;
            valid = 0;
        }
        ctx->ensure_resident_dynamic(buf);
        return true;
    }
};

struct Q4BoundLayer {
    int32_t layer_idx = 0;
    int32_t is_full_attn = 0;
    int32_t has_ple = 0;
    int32_t gdn_gate_sigmoid = 1;
    int32_t gdn_slot = -1;
    int32_t qsa_slot = -1;
    int32_t ple_slot = -1;

    Q4BoundHC attn_hc;
    Q4BoundHC mlp_hc;

    Q4BoundLinear ple_key_proj;
    Q4BoundLinear ple_val_proj;
    LamqBufRef ple_norm_key{nil, 0, 0};
    LamqBufRef ple_norm_query{nil, 0, 0};
    LamqBufRef ple_norm_conv{nil, 0, 0};
    LamqBufRef ple_conv_w{nil, 0, 0};

    Q4BoundLinear gdn_qkvz;
    Q4BoundLinear gdn_out_proj;
    LamqBufRef gdn_in_proj_ab{nil, 0, 0};
    LamqBufRef gdn_conv_w{nil, 0, 0};
    LamqBufRef gdn_A_exp_neg{nil, 0, 0};
    LamqBufRef gdn_dt_bias{nil, 0, 0};
    LamqBufRef gdn_norm_w{nil, 0, 0};

    Q4BoundLinear qsa_q_proj;
    Q4BoundLinear qsa_o_proj;
    LamqBufRef qsa_kv_idx_w{nil, 0, 0};
    Q4BoundLinear qsa_kv_idx_lin;
    LamqBufRef qsa_q_norm{nil, 0, 0};
    LamqBufRef qsa_k_norm{nil, 0, 0};
    LamqBufRef qsa_idx_q_norm{nil, 0, 0};
    LamqBufRef qsa_idx_k_norm{nil, 0, 0};

    Q4BoundLinear sh_gu;
    Q4BoundLinear sh_dn;
    LamqBufRef sh_gate_w{nil, 0, 0};
    LamqBufRef router_w{nil, 0, 0};
    int32_t router_w_bf16 = 0;
    LamqBufRef gu_s_in{nil, 0, 0};
    LamqBufRef dn_s_in_all{nil, 0, 0};
    Q4BoundMoESide gu_side;
    Q4BoundMoESide dn_side;
    Q4BoundSplitLayer split;
};

struct Q4BoundLMHead {
    uint32_t vocab_size = 0;
    uint32_t m0 = 0;
    uint32_t m1 = 0;
    uint32_t n_mats = 0;
    int32_t b0_is_bf16 = 1;
    LamqBufRef b0_dense{nil, 0, 0};
    LamqBufRef s_in{nil, 0, 0};
    LamqBufRef codes{nil, 0, 0};
    LamqBufRef scales{nil, 0, 0};
    LamqBufRef levels{nil, 0, 0};
    LamqBufRef dims{nil, 0, 0};
    LamqBufRef luts[7];
    LamqBufRef inv_perm{nil, 0, 0};
    id<MTLComputePipelineState> stage_pso[8] = {nil};
    uint32_t stage_sg[8] = {0};
    uint32_t stage_ntg[8] = {0};
    uint32_t tail_n_mats = 0;
    uint32_t tail_m = 0;
    uint32_t tail_mat_rows[8] = {0};
    LamqBufRef tail_hi4{nil, 0, 0};
    LamqBufRef tail_lo1{nil, 0, 0};
    LamqBufRef tail_scales{nil, 0, 0};
    LamqBufRef tail_r2{nil, 0, 0};
    LamqBufRef tail_lut32{nil, 0, 0};
    LamqBufRef tail_s_in{nil, 0, 0};
    LamqBufRef tail_mat_ends{nil, 0, 0};
    LamqBufRef top_to_vocab{nil, 0, 0};
    LamqBufRef tail_to_vocab{nil, 0, 0};
    Q4BoundLinear pre_q6;
};

// Scratch Arena Offsets (bump-allocated inside ONE static MTLBuffer!)
struct Q4ScratchLayout {
    size_t h_a = 0, h_b = 0, h_norm = 0;
    size_t hc_dn = 0, hc_mix = 0, hc_up = 0, hc_inj = 0, hc_inj_raw = 0, h_in = 0;
    size_t ple_k = 0, ple_v = 0, ple_gv = 0, ple_gvn = 0;
    size_t qkvz = 0, ab = 0, x_gdn = 0, y_gdn = 0, core = 0;
    size_t q_raw = 0, kv_idx = 0, q_rot = 0, gate = 0, iq_rot = 0;
    size_t o_part = 0, lse_part = 0, attn_gated = 0, group_ids = 0, qsa_scores = 0;
    size_t a_out = 0;
    size_t sh_gu = 0, sh_mid = 0, sh_dn = 0, sh_gate = 0;
    size_t r_logits = 0, r_eids = 0, r_topw = 0, moe_plan = 0, moe_f456_plan = 0;
    size_t xr_gu = 0, gu_out = 0, xr_dn = 0, dn_out = 0, m_out = 0;
    size_t h_final = 0, lm_xr = 0, lm_xr_tail = 0, lm_y0 = 0, lm_y1 = 0;
    size_t cert_x_norm = 0, cert_pre_vals = 0, cert_pre_ids = 0, cert_thresh = 0;
    size_t cert_surv_vals = 0, cert_surv_ids = 0, cert_surv_cnt = 0, cert_cand_list = 0;
    size_t mtp_en = 0, mtp_hn = 0, mtp_pe = 0, mtp_ph = 0, mtp_gate_args = 0;
    size_t df2_x_a = 0, df2_x_b = 0, df2_u = 0, df2_u2 = 0, df2_conv_c = 0;
    size_t df2_qkv = 0, df2_q_rot = 0, df2_k_blk = 0, df2_v_blk = 0, df2_att = 0;
    size_t df2_gu = 0, df2_mid = 0, df2_kv5 = 0, df2_hsel = 0;
    size_t df2_tk_ids = 0, df2_tk_vals = 0, df2_cand_ids = 0, df2_unary = 0, df2_scores = 0;
    size_t total_bytes = 0;
    uint32_t max_groups_cap = 0;

    void build(uint32_t max_groups, uint32_t m0, uint32_t m1, uint32_t n_mats, uint32_t tail_n_mats = 0u) {
        size_t off = 0;
        auto alloc = [&](size_t bytes) -> size_t {
            size_t cur = off;
            off = lamq_align_up(off + std::max<size_t>(bytes, 256u), 256u);
            return cur;
        };
        constexpr uint32_t TMAX = 16u;
        h_a = alloc(TMAX * 8192u * 2u);
        h_b = alloc(TMAX * 8192u * 2u);
        h_norm = alloc(TMAX * 8192u * 2u);
        hc_dn = alloc(TMAX * 512u * 2u);
        hc_mix = alloc(TMAX * 512u * 2u);
        hc_up = alloc(TMAX * 8192u * 2u);
        hc_inj = alloc(TMAX * 4u * 2u);
        hc_inj_raw = alloc(TMAX * 4u * 2u);
        h_in = alloc(TMAX * 2048u * 2u);

        ple_k = alloc(TMAX * 8192u * 2u);
        ple_v = alloc(TMAX * 2048u * 2u);
        ple_gv = alloc(TMAX * 8192u * 2u);
        ple_gvn = alloc(TMAX * 8192u * 2u);

        qkvz = alloc(TMAX * 12288u * 2u);
        ab = alloc(TMAX * 64u * 2u);
        x_gdn = alloc(TMAX * 8192u * 4u);
        y_gdn = alloc(TMAX * 4096u * 4u);
        core = alloc(TMAX * 4096u * 2u);

        q_raw = alloc(TMAX * 8192u * 2u);
        kv_idx = alloc(TMAX * 1664u * 2u);
        q_rot = alloc(16u * TMAX * 256u * 2u);
        gate = alloc(TMAX * 4096u * 2u);
        iq_rot = alloc(TMAX * 4u * 128u * 2u);
        o_part = alloc(16u * 16u * TMAX * 256u * 4u);
        lse_part = alloc(16u * 16u * TMAX * 4u);
        attn_gated = alloc(TMAX * 4096u * 2u);
        group_ids = alloc(TMAX * 512u * 4u);
        max_groups_cap = std::max<uint32_t>(max_groups, 1024u);
        qsa_scores = alloc((size_t)TMAX * max_groups_cap * 4u);

        a_out = alloc(TMAX * 2048u * 2u);
        sh_gu = alloc(TMAX * 1024u * 2u);
        sh_mid = alloc(TMAX * 512u * 2u);
        sh_dn = alloc(TMAX * 2048u * 2u);
        sh_gate = alloc(TMAX * 4u * 2u);
        r_logits = alloc(TMAX * 256u * 4u);
        r_eids = alloc(TMAX * 8u * 4u);
        r_topw = alloc(TMAX * 8u * 4u);
        moe_plan = alloc(520u * 4u);
        // Up to 64 sets of per-format unit counts follow the regular plan.
        moe_f456_plan = alloc((48u + 12u * 512u + 64u * 12u) * 4u);
        xr_gu = alloc(TMAX * 2048u * 2u);
        gu_out = alloc(TMAX * 8u * 1024u * 4u);
        xr_dn = alloc(TMAX * 8u * 512u * 2u);
        dn_out = alloc(TMAX * 8u * 2048u * 4u);
        m_out = alloc(TMAX * 2048u * 2u);

        h_final = alloc(TMAX * 2048u * 2u);
        lm_xr = alloc((size_t)std::max<uint32_t>(n_mats, 1u) * TMAX * 2048u * 2u);
        lm_xr_tail = alloc((size_t)std::max<uint32_t>(tail_n_mats, 1u) * TMAX * 2048u * 2u);
        lm_y0 = alloc((size_t)TMAX * std::max<uint32_t>(m0, 1u) * 4u);
        lm_y1 = alloc((size_t)TMAX * std::max<uint32_t>(m0 + m1, 1u) * 4u);
        cert_x_norm = alloc((size_t)std::max<uint32_t>(tail_n_mats, 8u) * TMAX * 4u);
        cert_pre_vals = alloc(TMAX * 64u * 4u);
        cert_pre_ids = alloc(TMAX * 64u * 4u);
        cert_thresh = alloc(TMAX * 4u);
        cert_surv_vals = alloc(TMAX * 2048u * 4u);
        cert_surv_ids = alloc(TMAX * 2048u * 4u);
        cert_surv_cnt = alloc(128u);
        cert_cand_list = alloc(262144u * 8u);
        mtp_en = alloc(TMAX * 2048u * 2u);
        mtp_hn = alloc(4u * TMAX * 2048u * 2u);
        mtp_pe = alloc(TMAX * 2048u * 2u);
        mtp_ph = alloc(4u * TMAX * 2048u * 2u);
        mtp_gate_args = alloc(64u * 16u);
        df2_x_a = alloc(TMAX * 2048u * 2u);
        df2_x_b = alloc(TMAX * 2048u * 2u);
        df2_u = alloc(TMAX * 2048u * 2u);
        df2_u2 = alloc(TMAX * 2048u * 2u);
        df2_conv_c = alloc(TMAX * 512u * 2u);
        df2_qkv = alloc(TMAX * 2560u * 2u);
        df2_q_rot = alloc(16u * TMAX * 128u * 2u);
        df2_k_blk = alloc(2u * TMAX * 128u * 2u);
        df2_v_blk = alloc(2u * TMAX * 128u * 2u);
        df2_att = alloc(TMAX * 2048u * 2u);
        df2_gu = alloc(TMAX * 12288u * 2u);
        df2_mid = alloc(TMAX * 6144u * 2u);
        df2_kv5 = alloc(8u * TMAX * 512u * 2u);
        df2_hsel = alloc(TMAX * 256u * 2u);
        df2_tk_ids = alloc(TMAX * 1024u * 4u);
        df2_tk_vals = alloc(TMAX * 1024u * 4u);
        df2_cand_ids = alloc(TMAX * 16u * 4u);
        df2_unary = alloc(TMAX * 16u * 4u);
        df2_scores = alloc(TMAX * 16u * 16u * 4u);
        total_bytes = off;
    }
};

// Static Rollback Arena (allocated lazily ONLY on first record_hist=1 speculative verify!).
struct Q4RollbackLayout {
    size_t gdn_prev_conv = 0, gdn_qkv_hist = 0, gdn_x_hist = 0, gdn_ab_hist = 0;
    size_t ple_prev_conv = 0, ple_gvn_hist = 0;
    size_t qsa_prev_ring = 0, qsa_ik_hist = 0;
    size_t gdn_conv_stride = 3u * 8192u * 2u;
    size_t gdn_qkv_stride = 16u * 8192u * 2u;
    size_t gdn_x_stride = 32u * 8192u * 4u;
    size_t gdn_ab_stride = 32u * 64u * 2u;
    size_t gdn_updates = 0, gdn_update_stride = 32u * (4096u + 32u) * 4u;
    size_t ple_conv_stride = 9u * 8192u * 2u;
    size_t ple_gvn_stride = 16u * 8192u * 2u;
    size_t qsa_ring_stride = 16u * 128u * 2u;
    size_t qsa_ik_stride = 16u * 128u * 2u;
    size_t total_bytes = 0;

    void build(uint32_t n_gdn, uint32_t n_ple, uint32_t n_qsa, uint32_t raw_ring) {
        size_t off = 0;
        auto alloc = [&](size_t bytes) -> size_t {
            size_t cur = off;
            off = lamq_align_up(off + std::max<size_t>(bytes, 256u), 256u);
            return cur;
        };
        qsa_ring_stride = (size_t)std::max<uint32_t>(raw_ring, 16u) * 128u * 2u;
        gdn_prev_conv = alloc((size_t)std::max<uint32_t>(n_gdn, 1u) * gdn_conv_stride);
        gdn_qkv_hist = alloc((size_t)std::max<uint32_t>(n_gdn, 1u) * gdn_qkv_stride);
        gdn_x_hist = alloc((size_t)std::max<uint32_t>(n_gdn, 1u) * gdn_x_stride);
        gdn_ab_hist = alloc((size_t)std::max<uint32_t>(n_gdn, 1u) * gdn_ab_stride);
        gdn_updates = alloc((size_t)n_gdn * gdn_update_stride);
        ple_prev_conv = alloc((size_t)std::max<uint32_t>(n_ple, 1u) * ple_conv_stride);
        ple_gvn_hist = alloc((size_t)std::max<uint32_t>(n_ple, 1u) * ple_gvn_stride);
        qsa_prev_ring = alloc((size_t)std::max<uint32_t>(n_qsa, 1u) * qsa_ring_stride);
        qsa_ik_hist = alloc((size_t)std::max<uint32_t>(n_qsa, 1u) * qsa_ik_stride);
        total_bytes = off;
    }
};

struct Q4BoundMTP {
    bool bound = false;
    LamqBufRef norm_emb{nil, 0, 0};
    LamqBufRef norm_hid{nil, 0, 0};
    Q4BoundLinear fc_emb;
    Q4BoundLinear fc_hid;
    Q4BoundLayer layer;
    Q4BoundHC final_mixer;
    Q4BoundLinear kv_idx_lin;
    uint32_t draft_stage_mats = 0;
    uint32_t draft_stage_rows = 0;
    uint32_t draft_tail_mats = 0;
    uint32_t draft_tail_rows = 0;
    id<MTLComputePipelineState> draft_stage_pso[8] = {nil};
    uint32_t draft_stage_sg[8] = {0};
    uint32_t draft_stage_ntg[8] = {0};
};

struct Q4BoundDF2Layer {
    LamqBufRef input_ln{nil, 0, 0};
    LamqBufRef post_ln{nil, 0, 0};
    LamqBufRef q_norm{nil, 0, 0};
    LamqBufRef k_norm{nil, 0, 0};
    Q4BoundLinear qkv_proj;
    Q4BoundLinear kv_proj;
    Q4BoundLinear o_proj;
    Q4BoundLinear gate_up_proj;
    Q4BoundLinear down_proj;
    LamqBufRef att_conv_base{nil, 0, 0};
    Q4BoundLinear att_conv_proj;
    LamqBufRef mlp_conv_base{nil, 0, 0};
    Q4BoundLinear mlp_conv_proj;
};

struct Q4BoundDF2 {
    bool bound = false;
    uint32_t n_layers = 0;
    uint32_t inter_size = 6144;
    uint32_t sliding_window = 2048;
    uint32_t is_causal = 1;
    uint32_t conv_taps = 2;
    uint32_t cb_bits = 0;
    float rms_norm_eps = 1e-6f;
    float log_rope_theta = 16.11809565f;
    float out_mult = 1.0f;
    float softcap = 0.0f;
    Q4BoundLinear fc;
    LamqBufRef hidden_norm{nil, 0, 0};
    LamqBufRef norm{nil, 0, 0};
    LamqBufRef mask_emb{nil, 0, 0};
    LamqBufRef sel_hidden_proj{nil, 0, 0};
    LamqBufRef pred_w{nil, 0, 0}, pred_sc{nil, 0, 0}, pred_bi{nil, 0, 0};
    LamqBufRef succ_w{nil, 0, 0}, succ_sc{nil, 0, 0}, succ_bi{nil, 0, 0};
    uint32_t wide_stage_mats = 0;
    uint32_t wide_stage_rows = 0;
    uint32_t wide_tail_mats = 0;
    uint32_t wide_tail_rows = 0;
    LamqBufRef wide_d_ids{nil, 0, 0};
    id<MTLComputePipelineState> wide_stage_pso[8] = {nil};
    uint32_t wide_stage_sg[8] = {0};
    uint32_t wide_stage_ntg[8] = {0};
    Q4BoundDF2Layer layers[8];

    id<MTLComputePipelineState> p_rmsnorm = nil, p_gconv = nil, p_prep_qkv = nil, p_store_kv = nil;
    id<MTLComputePipelineState> p_sdpa_sk = nil, p_sdpa_merge = nil, p_swiglu = nil, p_res_add = nil;
    id<MTLComputePipelineState> p_init_blk = nil, p_tk_part = nil, p_tk_merge = nil, p_lattice = nil;
};

} // namespace

struct Q4NativeEngine {
    LamqMetalContext *ctx = nullptr;
    id<MTLCommandQueue> prefill_queue = nil;
    bool model_bound = false;
    Q4BoundMTP mtp;
    Q4BoundDF2 df2;

    uint32_t n_layers = 0;
    uint32_t n_gdn = 0, n_qsa = 0, n_ple = 0;
    uint32_t indexer_budget = 2048;
    uint32_t indexer_gs = 4;
    int32_t has_gpu_embed = 0;
    int32_t has_gpu_rows = 0;
    int32_t is_split = 0;
    LamqBufRef embed_dense{nil, 0, 0};
    LamqBufRef embed_rows{nil, 0, 0};
    Q4BoundHC final_mixer;
    Q4BoundLMHead lm_head;
    std::vector<Q4BoundLayer> layers;
    std::vector<Q4ScreenKeys> qsa_keys;  // The last entry belongs to MTP.

    Q4ScratchLayout scr;
    id<NSObject> forward_heap = nil;
    Q4RollbackLayout rb;
    uint32_t delta_first = 0, delta_count = 0;
    id<MTLBuffer> rb_buf = nil;
    size_t rb_cap = 0;
    bool use_serial = false;

    // Split-pack staging buffers (allocated lazily ONLY when is_split != 0!)
    static constexpr size_t kSplitPlanAOff      = 0u;
    static constexpr size_t kSplitSubSlotsAOff  = 18432u;
    static constexpr size_t kSplitSubEidsAOff   = 18688u;
    static constexpr size_t kSplitPlanBOff      = 24576u;
    static constexpr size_t kSplitSubSlotsBOff  = 43008u;
    static constexpr size_t kSplitSubEidsBOff   = 43264u;
    static constexpr size_t kSplitColdGuCoffOff = 45056u;
    static constexpr size_t kSplitColdGuSoffOff = 46080u;
    static constexpr size_t kSplitColdDnCoffOff = 47104u;
    static constexpr size_t kSplitColdDnSoffOff = 48128u;
    static constexpr size_t kSplitColdSignOff   = 49152u;
    static constexpr size_t kSplitPlanCOff      = 57344u;
    static constexpr size_t kSplitSubSlotsCOff  = 75776u;
    static constexpr size_t kSplitSubEidsCOff   = 76032u;
    id<MTLBuffer> split_meta_buf = nil;
    id<MTLBuffer> cold_stage_buf = nil;
    size_t cold_stage_cap = 0;
    std::vector<uint8_t> cold_cpu_stage;
    double split_read_ema_ms = 0.0;
    int split_overlap_mode = -1; // -1=auto, 0=never, 1=always

    // Reusable per-forward wrapped cache-ref vectors (zero heap alloc/free per token!)
    std::vector<LamqBufRef> c_gdn_conv, c_gdn_rec, c_gdn_alt, c_ple_conv;
    std::vector<LamqBufRef> c_kc, c_ks, c_kb, c_vc, c_vs, c_vb, c_qraw, c_qcmp;

    void clear_cache_refs() {
        auto reset = [](std::vector<LamqBufRef> &vec) {
            for (auto &ref : vec) ref = {nil, 0, 0};
        };
        reset(c_gdn_conv);
        reset(c_gdn_rec);
        reset(c_gdn_alt);
        reset(c_ple_conv);
        reset(c_kc);
        reset(c_ks);
        reset(c_kb);
        reset(c_vc);
        reset(c_vs);
        reset(c_vb);
        reset(c_qraw);
        reset(c_qcmp);
    }

    // Persistent unified-memory I/O staging buffer (zero per-token mx.zeros / mx.eval overhead!)
    id<MTLBuffer> io_buf = nil;
    size_t io_x_off = 0, io_ple_off = 0, io_logits_off = 0, io_wide_off = 0, io_final_off = 0, io_aux_off = 0;
    size_t io_amx_ids_off = 0, io_amx_vals_off = 0, io_amx_pids_off = 0, io_amx_pvals_off = 0;
    size_t io_topk_ids_off = 0, io_topk_probs_off = 0, io_cert_qcnt_off = 0, io_cert_ovf_off = 0;
    size_t io_split_eids_off = 0, io_mtp_anchor_qr_off = 0;
    size_t io_mtp_prompt_cands_off = 0, io_mtp_gate_state_off = 0, io_mtp_gate_tpl_off = 0;
    size_t io_cap = 0;
    uint32_t mtp_prompt_cands_n = 0u;
    int32_t mtp_tail_buckets = -1; // Full configured draft vocabulary.

    struct Q4GateCtx {
        id<MTLBuffer> args_buf = nil;
        NSUInteger args_off = 0;
        uint32_t *tpl_cpu = nullptr; // [64 * 4] in io_buf
        uint32_t n_slots = 1u;       // slot 0 reserved for dynamic qsa_score grid
        int32_t qsa_score_slot = 0;

        uint32_t slot_for(MTLSize grid, bool is_qsa_score = false) {
            if (is_qsa_score) return (uint32_t)qsa_score_slot;
            const uint32_t gx = (uint32_t)grid.width;
            const uint32_t gy = (uint32_t)grid.height;
            const uint32_t gz = (uint32_t)grid.depth;
            for (uint32_t i = 1u; i < n_slots; ++i) {
                if (tpl_cpu[i * 4u + 0u] == gx && tpl_cpu[i * 4u + 1u] == gy && tpl_cpu[i * 4u + 2u] == gz) {
                    return i;
                }
            }
            if (n_slots >= 64u) return 63u;
            const uint32_t idx = n_slots++;
            tpl_cpu[idx * 4u + 0u] = gx;
            tpl_cpu[idx * 4u + 1u] = gy;
            tpl_cpu[idx * 4u + 2u] = gz;
            tpl_cpu[idx * 4u + 3u] = 0u;
            return idx;
        }
    };
    mutable Q4GateCtx *active_gate = nullptr;

    void dispatch_tgs(LamqMtl4Pass &pass, MTLSize grid, MTLSize tg, bool is_qsa_score = false) const {
        if (active_gate != nullptr) {
            const uint32_t slot = active_gate->slot_for(grid, is_qsa_score);
            pass.dispatch_indirect(active_gate->args_buf, active_gate->args_off + (NSUInteger)slot * 16u, tg);
        } else {
            pass.dispatch_tgs(grid, tg);
        }
    }

    void resolve_mtp_draft_tail(
        uint32_t &out_coarse_mats,
        uint32_t &out_coarse_rows,
        uint32_t &out_prompt_n
    ) const {
        const auto &bm = mtp;
        const auto &bh = lm_head;
        if (mtp_pre_only || bh.tail_n_mats == 0u) {
            out_coarse_mats = 0u;
            out_coarse_rows = 0u;
            out_prompt_n = 0u;
            return;
        }
        out_prompt_n = std::min<uint32_t>(mtp_prompt_cands_n, 2048u);
        if (mtp_tail_buckets < 0) {
            out_coarse_mats = bm.draft_tail_mats;
            out_coarse_rows = bm.draft_tail_rows;
            return;
        }
        const uint32_t cm = std::min<uint32_t>((uint32_t)mtp_tail_buckets, bm.draft_tail_mats);
        uint32_t cr = 0u;
        for (uint32_t i = 0u; i < cm; ++i) cr += bh.tail_mat_rows[i];
        out_coarse_mats = cm;
        out_coarse_rows = cr;
    }

    // Track static residency allocations for replaceable drafters (removed cleanly on rebind/destroy)
    std::vector<id<MTLBuffer>> mtp_res_bufs;
    std::vector<id<MTLBuffer>> df2_res_bufs;

    void track_drafter_buf(std::vector<id<MTLBuffer>> *reg, id<MTLBuffer> buf) {
        if (!reg || !buf) return;
        ctx->ensure_resident_static(buf);
        reg->push_back(buf);
    }
    void release_drafter_bufs(std::vector<id<MTLBuffer>> &reg) {
        for (id<MTLBuffer> b : reg) {
            ctx->remove_resident_static(b);
            ctx->remove_resident_file(b);
        }
        if (ctx->res_file_requested) ctx->flush_file_residency();
        reg.clear();
    }

    // Cached PSOs for hot dispatch (zero hash-map lookups per layer!)
    id<MTLComputePipelineState> p_q8[8] = {nil}, p_q8_sk[8] = {nil}, p_q6[8] = {nil}, p_q6_sk[16] = {nil}, p_q6_lm[8] = {nil}, p_q5[8] = {nil}, p_q5_sk[8] = {nil}, p_q5_lm[8] = {nil}, p_q4[8] = {nil}, p_q4_wk[8] = {nil};
    id<MTLComputePipelineState> p_bf16[8] = {nil}, p_fp16[8] = {nil}, p_bf12[8] = {nil};
    id<MTLComputePipelineState> p_nax_bf16 = nil, p_nax_q8 = nil, p_nax_q6 = nil, p_nax_q6_bn32 = nil, p_nax_q5 = nil, p_nax_q5_bn32 = nil, p_nax_q4 = nil;
    id<MTLComputePipelineState> p_nax8_bf16 = nil, p_nax8_q8 = nil, p_nax8_q6 = nil, p_nax8_q6_bn32 = nil, p_nax8_q5 = nil, p_nax8_q5_bn32 = nil, p_nax8_q4 = nil;
    uint32_t nax8_min_T = 9u;
    uint32_t nax8_q6_min_T = 9u;
    uint32_t nax8_q5_min_T = 7u;
    uint32_t cert_nax_min_T = 8u;
    bool moe_nobar = true;
    bool mtp_pre_only = false;
    bool mtp_coarse_hi4 = true;
    uint32_t mtp_coarse_k_steps = 2u; // 2 -> K=512 (12.6 MB, 100.0% top-20 recall at z=3.5), 4 -> K=1024
    float mtp_coarse_z = 3.5f;
    id<MTLComputePipelineState> p_lm_bf16[8] = {nil}, p_lm_fp16[8] = {nil};
    id<MTLComputePipelineState> p_router_f32[8] = {nil}, p_router_bf16[8] = {nil};
    id<MTLComputePipelineState> p_hc_upmix_q8[8] = {nil}, p_hc_upmix_q8_wide = nil;
    id<MTLComputePipelineState> p_hc_upmix_q6[8] = {nil}, p_hc_upmix_q6_wide = nil;
    id<MTLComputePipelineState> p_hc_upmix_q4[8] = {nil}, p_hc_upmix_q4_wide = nil;
    id<MTLComputePipelineState> p_argmax = nil, p_argmax_part = nil, p_argmax_reduce = nil;
    id<MTLComputePipelineState> p_rht2048 = nil, p_rht2048_multi = nil, p_swiglu_rht512 = nil;
    id<MTLComputePipelineState> p_embed_tile = nil, p_ple_gate = nil, p_ple_conv = nil, p_ple_rb = nil;
    id<MTLComputePipelineState> p_ple_conv_tree = nil, p_ple_commit_path = nil;
    id<MTLComputePipelineState> p_hc_group_norm = nil, p_hc_silu_inj = nil, p_hc_inj_only = nil;
    id<MTLComputePipelineState> p_hc_mix = nil, p_hc_combine_norm = nil;
    id<MTLComputePipelineState> p_gdn_pre = nil, p_gdn_conv_rb = nil, p_gdn_step = nil, p_gdn_post = nil;
    id<MTLComputePipelineState> p_gdn_pre_tree = nil, p_gdn_conv_commit_path = nil, p_gdn_step_tree = nil, p_gdn_step_path = nil;
    id<MTLComputePipelineState> p_qsa_prep_q = nil, p_qsa_prep_iq = nil, p_qsa_update_ik = nil, p_qsa_raw_rb = nil;
    id<MTLComputePipelineState> p_qsa_save_ik_tree = nil, p_qsa_commit_ik_path = nil, p_qsa_compact_kv_path = nil;
    id<MTLComputePipelineState> p_qsa_kv_store[3] = {nil}; // 0:bf16, 1:q8, 2:q4
    id<MTLComputePipelineState> p_qsa_score = nil, p_qsa_topk = nil;
    id<MTLComputePipelineState> p_qsa_peaks = nil, p_qsa_top512 = nil;
    id<MTLComputePipelineState> p_qsa_pack = nil, p_qsa_screen = nil, p_qsa_bound = nil, p_qsa_rescore = nil;
    id<MTLComputePipelineState> p_qsa_dense_sdpa[3] = {nil}, p_qsa_sparse_sdpa[3] = {nil};
    id<MTLComputePipelineState> p_qsa_dense_sdpa_sgm[3] = {nil}, p_qsa_sparse_sdpa_sgm[3] = {nil};
    id<MTLComputePipelineState> p_qsa_dense_sdpa_m[3][3] = {{nil}}; // [kv_idx_mode][TB-2: 0=m2, 1=m3, 2=m4]
    id<MTLComputePipelineState> p_qsa_merge_gate = nil;
    id<MTLComputePipelineState> p_router_top8 = nil, p_router_top8_plan_f456 = nil, p_sh_swiglu = nil, p_moe_reduce = nil;
    id<MTLComputePipelineState> p_moe_reduce_hc_combine_norm = nil;
    id<MTLComputePipelineState> p_moe_reduce_hc_combine_norm_shared = nil;
    id<MTLComputePipelineState> p_swiglu_rht512_bits_sub = nil;
    id<MTLComputePipelineState> p_moe_plan_f456 = nil;
    id<MTLComputePipelineState> p_moe_gu_t1[3] = {nil}, p_moe_gu_g[3] = {nil};
    id<MTLComputePipelineState> p_moe_dn_t1[3] = {nil}, p_moe_dn_g[3] = {nil};
    id<MTLComputePipelineState> p_lm_scatter = nil, p_copy_strided = nil;
    id<MTLComputePipelineState> p_mtp_pre_norm = nil, p_mtp_fc_add_norm = nil;
    id<MTLComputePipelineState> p_concat_logits = nil, p_top2_prob = nil;
    id<MTLComputePipelineState> p_cert_x_norm = nil, p_cert_prefix_topk = nil;
    id<MTLComputePipelineState> p_cert_filter[8] = {nil}, p_mtp_coarse_filter[4] = {nil};
    id<MTLComputePipelineState> p_nax8_cert4p1_filter = nil, p_nax16_cert4p1_filter = nil;
    id<MTLComputePipelineState> p_cert_prep_refine = nil, p_cert_refine = nil, p_cert_full[8] = {nil};
    id<MTLComputePipelineState> p_cert_scatter_pre = nil, p_cert_merge = nil;
    id<MTLComputePipelineState> p_cert_copy_cands = nil, p_mtp_chain_gate = nil;

    bool cache_psos() {
        auto get = [&](const char *nm) -> id<MTLComputePipelineState> { return ctx->pso(nm); };
        char buf[64];
        for (uint32_t t = 1; t <= 8; ++t) {
            std::snprintf(buf, sizeof(buf), "lamq_q8_g64_t%u_bf16", t); p_q8[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_q8_g64_sk_t%u_bf16", t); p_q8_sk[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_q6_g64_t%u_bf16", t); p_q6[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_q6_g64_sk_t%u_bf16", t); p_q6_sk[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_q6_g64_lm_t%u_f32", t); p_q6_lm[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_q5_g64_t%u_bf16", t); p_q5[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_q5_g64_sk_t%u_bf16", t); p_q5_sk[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_q5_g64_lm_t%u_f32", t); p_q5_lm[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_q4_g64_t%u_bf16", t); p_q4[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_q4_g64_wk_t%u_bf16", t); p_q4_wk[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_bf16_t%u_bf16", t); p_bf16[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_fp16_t%u_bf16", t); p_fp16[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_bf12_t%u_bf16", t); p_bf12[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_bf16_lm_t%u_f32", t); p_lm_bf16[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_fp16_lm_t%u_f32", t); p_lm_fp16[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "q4_router_f32_t%u", t); p_router_f32[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "q4_router_bf16_t%u", t); p_router_bf16[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "q4_hc_up_mix_q8_t%u", t); p_hc_upmix_q8[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "q4_hc_up_mix_q6_t%u", t); p_hc_upmix_q6[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "q4_cert4p1_filter_t%u_f32", t); p_cert_filter[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "q4_cert4p1_full_t%u_f32", t); p_cert_full[t - 1] = get(buf);
            if (!p_q8[t - 1] || !p_q8_sk[t - 1] || !p_q6[t - 1] || !p_q6_sk[t - 1] || !p_q6_lm[t - 1] || !p_q5[t - 1] || !p_q5_sk[t - 1] || !p_q5_lm[t - 1] || !p_q4[t - 1] || !p_bf16[t - 1] || !p_fp16[t - 1] ||
                !p_bf12[t - 1] || !p_lm_bf16[t - 1] || !p_lm_fp16[t - 1] || !p_router_f32[t - 1] ||
                !p_router_bf16[t - 1] || !p_hc_upmix_q8[t - 1] || !p_hc_upmix_q6[t - 1] || !p_cert_filter[t - 1] || !p_cert_full[t - 1]) {
                return false;
            }
        }
        for (uint32_t t = 9; t <= 16; ++t) {
            std::snprintf(buf, sizeof(buf), "lamq_q6_g64_sk_t%u_bf16", t);
            p_q6_sk[t - 1] = get(buf);
            if (!p_q6_sk[t - 1]) return false;
        }
        p_nax_bf16 = get("lamq_nax_bf16_gemm");
        p_nax_q8 = get("lamq_nax_q8_g64_gemm");
        p_nax_q6 = get("lamq_nax_q6_g64_gemm");
        p_nax_q6_bn32 = get("lamq_nax_q6_g64_bn32_gemm");
        p_nax_q5 = get("lamq_nax_q5_g64_gemm");
        p_nax_q5_bn32 = get("lamq_nax_q5_g64_bn32_gemm");
        p_nax_q4 = get("lamq_nax_q4_g64_gemm");
        p_nax8_bf16 = get("lamq_nax8_bf16_gemm");
        p_nax8_q8 = get("lamq_nax8_q8_g64_gemm");
        p_nax8_q6 = get("lamq_nax8_q6_g64_gemm");
        p_nax8_q6_bn32 = get("lamq_nax8_q6_g64_bn32_gemm");
        p_nax8_q5 = get("lamq_nax8_q5_g64_gemm");
        p_nax8_q5_bn32 = get("lamq_nax8_q5_g64_bn32_gemm");
        p_nax8_q4 = get("lamq_nax8_q4_g64_gemm");
        if (const char *env_nax = std::getenv("LAMQ_Q4_NAX8_MIN_T")) {
            int v = std::atoi(env_nax);
            if (v > 0) nax8_min_T = (uint32_t)v;
        }
        if (const char *env_q6 = std::getenv("LAMQ_Q4_NAX8_Q6_MIN_T")) {
            int v = std::atoi(env_q6);
            if (v > 0) nax8_q6_min_T = (uint32_t)v;
        }
        if (const char *env_q5 = std::getenv("LAMQ_Q4_NAX8_Q5_MIN_T")) {
            int v = std::atoi(env_q5);
            if (v > 0) nax8_q5_min_T = (uint32_t)v;
        }
        if (const char *env_cn = std::getenv("LAMQ_Q4_CERT_NAX_MIN_T")) {
            int v = std::atoi(env_cn);
            if (v > 0) cert_nax_min_T = (uint32_t)v;
        }
        if (const char *env_mb = std::getenv("LAMQ_Q4_MOE_NOBAR")) {
            moe_nobar = (std::atoi(env_mb) != 0);
        }
        if (const char *env_mp = std::getenv("LAMQ_Q4_MTP_PRE_ONLY")) {
            mtp_pre_only = (std::atoi(env_mp) != 0);
        }
        if (const char *env_mtb = std::getenv("LAMQ_QWEN4_MTP_TAIL_BUCKETS")) {
            mtp_tail_buckets = std::atoi(env_mtb);
        }
        for (uint32_t t = 1u; t <= 8u; ++t) {
            std::snprintf(buf, sizeof(buf), "q4_hc_up_mix_q4_t%u", t);
            p_hc_upmix_q4[t - 1u] = get(buf);
        }
        p_hc_upmix_q8_wide = get("q4_hc_up_mix_q8_wide");
        p_hc_upmix_q6_wide = get("q4_hc_up_mix_q6_wide");
        p_hc_upmix_q4_wide = get("q4_hc_up_mix_q4_wide");
        p_nax8_cert4p1_filter = get("q4_nax8_cert4p1_filter_bn32_f32");
        p_nax16_cert4p1_filter = get("q4_nax16_cert4p1_filter_bn32_f32");
        if (const char *env_mc = std::getenv("LAMQ_Q4_MTP_COARSE_HI4")) {
            mtp_coarse_hi4 = (std::atoi(env_mc) != 0);
        }
        if (const char *env_mk = std::getenv("LAMQ_Q4_MTP_COARSE_U32")) {
            int v = std::atoi(env_mk);
            if (v == 64 || v == 128) mtp_coarse_k_steps = (uint32_t)(v / 32);
        }
        if (const char *env_mz = std::getenv("LAMQ_Q4_MTP_COARSE_Z")) {
            float v = (float)std::atof(env_mz);
            if (v > 0.5f && v < 20.0f) mtp_coarse_z = v;
        }
        p_argmax = get("lamq_argmax_f32");
        p_argmax_part = get("lamq_argmax_part_f32");
        p_argmax_reduce = get("lamq_argmax_reduce_f32");
        p_rht2048 = get("lamq_rht2048_f16");
        p_rht2048_multi = get("lamq_rht2048_multi_f16");
        p_swiglu_rht512 = get("lamq_swiglu_rht512_f16");
        p_embed_tile = get("q4_embed_tile_bf16");
        p_ple_gate = get("q4_ple_gate_val_bf16");
        p_ple_conv = get("q4_ple_conv_add_bf16");
        p_ple_rb = get("q4_ple_conv_rollback_bf16");
        p_ple_conv_tree = get("q4_ple_conv_add_tree_bf16");
        p_ple_commit_path = get("q4_ple_conv_commit_path_bf16");
        p_hc_group_norm = get("q4_hc_group_norm_2048");
        p_hc_silu_inj = get("q4_hc_silu_inj_bf16");
        p_hc_inj_only = get("q4_hc_inj_only_bf16");
        p_hc_mix = get("q4_hc_mix_bf16");
        p_hc_combine_norm = get("q4_hc_combine_norm_2048");
        p_gdn_pre = get("q4_gdn_pre_bf16");
        p_gdn_conv_rb = get("q4_gdn_conv_rollback_bf16");
        p_gdn_step = get("q4_gdn_step_ab_f32");
        p_gdn_post = get("q4_gdn_post_bf16");
        p_gdn_pre_tree = get("q4_gdn_pre_tree_bf16");
        p_gdn_conv_commit_path = get("q4_gdn_conv_commit_path_bf16");
        p_gdn_step_tree = get("q4_gdn_step_tree_ab_f32");
        p_gdn_step_path = get("q4_gdn_step_path_ab_f32");
        p_qsa_prep_q = get("q4_qsa_prep_q_bf16");
        p_qsa_prep_iq = get("q4_qsa_prep_iq_bf16");
        p_qsa_update_ik = get("q4_qsa_update_ik_bf16");
        p_qsa_raw_rb = get("q4_qsa_raw_rollback_bf16");
        p_qsa_save_ik_tree = get("q4_qsa_save_ik_tree_bf16");
        p_qsa_commit_ik_path = get("q4_qsa_commit_ik_path_bf16");
        p_qsa_compact_kv_path = get("q4_qsa_compact_kv_path");
        p_qsa_kv_store[0] = get("q4_qsa_prep_kv_store_bf16");
        p_qsa_kv_store[1] = get("q4_qsa_prep_kv_store_q8");
        p_qsa_kv_store[2] = get("q4_qsa_prep_kv_store_q4");
        p_qsa_score = get("q4_qsa_score_f32");
        p_qsa_topk = get("q4_qsa_topk_groups_u32");
        p_qsa_peaks = get("q4_qsa_peaks_u32");
        p_qsa_top512 = get("q4_qsa_top512_u32");
        if (ctx->supports_metal4) {
            p_qsa_pack = get("q4_qsa_pack");
            p_qsa_screen = get("q4_qsa_screen_nax");
            p_qsa_bound = get("q4_qsa_screen_bound");
            p_qsa_rescore = get("q4_qsa_rescore");
        }
        p_qsa_dense_sdpa[0] = get("q4_qsa_dense_sdpa_splitk_bf16");
        p_qsa_dense_sdpa[1] = get("q4_qsa_dense_sdpa_splitk_q8");
        p_qsa_dense_sdpa[2] = get("q4_qsa_dense_sdpa_splitk_q4");
        p_qsa_dense_sdpa_sgm[0] = get("q4_qsa_dense_sdpa_sgm_bf16");
        p_qsa_dense_sdpa_sgm[1] = get("q4_qsa_dense_sdpa_sgm_q8");
        p_qsa_dense_sdpa_sgm[2] = get("q4_qsa_dense_sdpa_sgm_q4");
        p_qsa_sparse_sdpa_sgm[0] = get("q4_qsa_sparse_sdpa_sgm_bf16");
        p_qsa_sparse_sdpa_sgm[1] = get("q4_qsa_sparse_sdpa_sgm_q8");
        p_qsa_sparse_sdpa_sgm[2] = get("q4_qsa_sparse_sdpa_sgm_q4");
        {
            static const char *kKvTag[3] = {"bf16", "q8", "q4"};
            for (uint32_t km = 0u; km < 3u; ++km) {
                for (uint32_t tb = 2u; tb <= 4u; ++tb) {
                    std::snprintf(buf, sizeof(buf), "q4_qsa_dense_sdpa_m%u_%s", tb, kKvTag[km]);
                    p_qsa_dense_sdpa_m[km][tb - 2u] = get(buf);
                }
            }
        }
        p_qsa_sparse_sdpa[0] = get("q4_qsa_sparse_sdpa_splitk_bf16");
        p_qsa_sparse_sdpa[1] = get("q4_qsa_sparse_sdpa_splitk_q8");
        p_qsa_sparse_sdpa[2] = get("q4_qsa_sparse_sdpa_splitk_q4");
        p_qsa_merge_gate = get("q4_qsa_split_merge_gate_bf16");
        p_router_top8 = get("q4_router_top8_256_u32");
        p_router_top8_plan_f456 = get("q4_router_top8_plan_f456");
        p_sh_swiglu = get("q4_shared_swiglu_bf16");
        p_moe_reduce = get("q4_moe_reduce_bf16");
        p_moe_reduce_hc_combine_norm = get("q4_moe_reduce_hc_combine_norm_bf16");
        p_moe_reduce_hc_combine_norm_shared = get("q4_moe_reduce_hc_combine_norm_shared_bf16");
        p_swiglu_rht512_bits_sub = get("q4_swiglu_rht512_bits_sub_f16");
        p_moe_plan_f456 = get("q4_moe_plan_f456");
        p_moe_gu_t1[0] = get("q4_moe_gu_r2_t1"); p_moe_gu_t1[1] = get("q4_moe_gu_r3_t1"); p_moe_gu_t1[2] = get("q4_moe_gu_r4_t1");
        p_moe_gu_g[0]  = get("q4_moe_gu_r2_g");  p_moe_gu_g[1]  = get("q4_moe_gu_r3_g");  p_moe_gu_g[2]  = get("q4_moe_gu_r4_g");
        p_moe_dn_t1[0] = get("q4_moe_dn_r2_t1"); p_moe_dn_t1[1] = get("q4_moe_dn_r3_t1"); p_moe_dn_t1[2] = get("q4_moe_dn_r4_t1");
        p_moe_dn_g[0]  = get("q4_moe_dn_r2_g");  p_moe_dn_g[1]  = get("q4_moe_dn_r3_g");  p_moe_dn_g[2]  = get("q4_moe_dn_r4_g");
        p_lm_scatter = get("q4_lm_scatter_inv_perm_f32");
        p_copy_strided = get("q4_copy_strided_bf16");
        p_mtp_pre_norm = get("q4_mtp_pre_norm_bf16");
        p_mtp_fc_add_norm = get("q4_mtp_fc_add_norm_2048");
        p_concat_logits = get("q4_concat_logits_f32");
        p_top2_prob = get("lamq_top2_prob_f32");
        p_cert_x_norm = get("q4_cert4p1_x_norm_f16");
        p_cert_prefix_topk = get("q4_cert4p1_prefix_topk_f32");
        for (uint32_t t = 1u; t <= 4u; ++t) {
            std::snprintf(buf, sizeof(buf), "q4_mtp_cert4p1_coarse_filter_t%u_f32", t);
            p_mtp_coarse_filter[t - 1u] = get(buf);
        }
        p_cert_prep_refine = get("q4_cert4p1_prep_refine");
        p_cert_refine = get("q4_cert4p1_refine_f32");
        p_cert_scatter_pre = get("q4_cert4p1_scatter_prefix_f32");
        p_cert_merge = get("q4_cert4p1_merge_f32");
        p_cert_copy_cands = get("q4_cert4p1_copy_cands_u32");
        p_mtp_chain_gate = get("q4_mtp_chain_gate_f32");
        return p_argmax && p_argmax_part && p_argmax_reduce && p_rht2048 && p_rht2048_multi && p_swiglu_rht512 && p_embed_tile && p_ple_gate &&
               p_ple_conv && p_ple_rb && p_ple_conv_tree && p_ple_commit_path && p_hc_group_norm && p_hc_silu_inj && p_hc_inj_only &&
               p_hc_mix && p_hc_combine_norm && p_gdn_pre && p_gdn_conv_rb && p_gdn_step &&
               p_gdn_post && p_gdn_pre_tree && p_gdn_conv_commit_path && p_gdn_step_tree && p_gdn_step_path &&
               p_qsa_prep_q && p_qsa_prep_iq && p_qsa_update_ik && p_qsa_raw_rb &&
               p_qsa_save_ik_tree && p_qsa_commit_ik_path && p_qsa_compact_kv_path &&
               p_qsa_kv_store[0] && p_qsa_kv_store[1] && p_qsa_kv_store[2] &&
               p_qsa_score && p_qsa_topk && p_qsa_peaks && p_qsa_top512 && p_qsa_dense_sdpa[0] && p_qsa_sparse_sdpa[0] &&
               p_qsa_merge_gate && p_router_top8 && p_router_top8_plan_f456 && p_sh_swiglu && p_moe_reduce &&
               p_moe_reduce_hc_combine_norm && p_swiglu_rht512_bits_sub &&
               p_moe_plan_f456 && p_moe_gu_t1[0] && p_moe_gu_t1[1] && p_moe_gu_t1[2] &&
               p_moe_gu_g[0] && p_moe_gu_g[1] && p_moe_gu_g[2] &&
               p_moe_dn_t1[0] && p_moe_dn_t1[1] && p_moe_dn_t1[2] &&
               p_moe_dn_g[0] && p_moe_dn_g[1] && p_moe_dn_g[2] &&
               p_lm_scatter && p_copy_strided && p_mtp_pre_norm && p_mtp_fc_add_norm && p_concat_logits && p_top2_prob &&
               p_cert_x_norm && p_cert_prefix_topk && p_cert_prep_refine && p_cert_refine && p_cert_scatter_pre && p_cert_merge &&
               p_cert_copy_cands && p_mtp_chain_gate;
    }

    id<MTLBuffer> ensure_rb(uint32_t raw_ring) {
        rb.build(n_gdn, n_ple, n_qsa, raw_ring);
        const size_t aligned = lamq_align_up(std::max<size_t>(rb.total_bytes, 16384u), 16384u);
        if (rb_buf != nil && rb_cap >= aligned) return rb_buf;
        if (rb_buf != nil) ctx->remove_resident_static(rb_buf);
        rb_buf = [ctx->device newBufferWithLength:aligned options:MTLResourceStorageModeShared];
        rb_cap = rb_buf ? aligned : 0;
        delta_count = 0;
        if (rb_buf != nil) ctx->ensure_resident_static(rb_buf);
        return rb_buf;
    }

    id<MTLBuffer> ensure_io(uint32_t vocab_size, uint32_t max_aux_slots = 16u) {
        size_t off = 0;
        auto alloc = [&](size_t bytes) -> size_t {
            size_t cur = off;
            off = lamq_align_up(off + std::max<size_t>(bytes, 256u), 256u);
            return cur;
        };
        io_x_off = alloc(16u * 2048u * 2u);
        io_ple_off = alloc(16u * 2048u * 2u);
        io_wide_off = alloc(16u * 8192u * 2u);
        io_final_off = alloc(16u * 2048u * 2u);
        io_aux_off = alloc((size_t)16u * max_aux_slots * 2048u * 2u);
        io_amx_ids_off = alloc(128u);
        io_amx_vals_off = alloc(128u);
        io_amx_pids_off = alloc(16u * 64u * 4u);
        io_amx_pvals_off = alloc(16u * 64u * 4u);
        io_topk_ids_off = alloc(16u * 64u * 4u);
        io_topk_probs_off = alloc(16u * 64u * 4u);
        io_cert_qcnt_off = alloc(128u);
        io_cert_ovf_off = alloc(16u * 64u);
        io_split_eids_off = alloc(512u);
        io_mtp_anchor_qr_off = alloc(16u * 256u * 2u);
        io_mtp_prompt_cands_off = alloc(2048u * 8u);
        io_mtp_gate_state_off = alloc(64u);
        io_mtp_gate_tpl_off = alloc(64u * 16u);
        io_logits_off = alloc((size_t)16u * std::max<uint32_t>(vocab_size, 1u) * 4u);
        const size_t aligned = lamq_align_up(off, 16384u);
        if (io_buf != nil && io_cap >= aligned) return io_buf;
        if (io_buf != nil) ctx->remove_resident_static(io_buf);
        io_buf = [ctx->device newBufferWithLength:aligned options:MTLResourceStorageModeShared];
        io_cap = io_buf ? aligned : 0;
        if (io_buf != nil) ctx->ensure_resident_static(io_buf);
        return io_buf;
    }

    id<MTLBuffer> ensure_split_meta() {
        if (split_meta_buf != nil) return split_meta_buf;
        split_meta_buf = [ctx->device newBufferWithLength:98304u options:MTLResourceStorageModeShared];
        if (split_meta_buf != nil) ctx->ensure_resident_static(split_meta_buf);
        return split_meta_buf;
    }

    id<MTLBuffer> ensure_cold_stage(size_t needed_bytes) {
        const size_t aligned = lamq_align_up(std::max<size_t>(needed_bytes + 64u, 65536u), 16384u);
        if (cold_stage_buf != nil && cold_stage_cap >= aligned) return cold_stage_buf;
        if (cold_stage_buf != nil) ctx->remove_resident_static(cold_stage_buf);
        cold_stage_buf = [ctx->device newBufferWithLength:aligned options:MTLResourceStorageModeShared];
        cold_stage_cap = cold_stage_buf ? aligned : 0;
        if (cold_stage_buf != nil) ctx->ensure_resident_static(cold_stage_buf);
        return cold_stage_buf;
    }

    bool bind_split_layer(const Q4SplitLayerDesc &d, Q4BoundSplitLayer &s) {
        s.is_split = (d.is_split != 0);
        if (!s.is_split) return true;
        s.has_dyn_pool = (d.has_dyn_pool != 0);
        s.gu_f456_mask = d.gu_f456_mask;
        s.dn_f456_mask = d.dn_f456_mask;
        if (s.gu_f456_mask == 0u || s.dn_f456_mask == 0u) return false;
        for (int i = 0; i < 7; ++i) {
            s.gu_luts[i] = ctx->wrap(d.gu_luts[i], false);
            s.dn_luts[i] = ctx->wrap(d.dn_luts[i], false);
        }
        std::memcpy(s.gu_fid, d.gu_fid, sizeof(s.gu_fid));
        std::memcpy(s.dn_fid, d.dn_fid, sizeof(s.dn_fid));
        std::memcpy(s.hot_id_map, d.hot_id_map, sizeof(s.hot_id_map));
        s.cold_fd = d.cold_fd;
        s.cold_dir_fd = d.cold_dir_fd;
        s.cold_ubc_fd = d.cold_ubc_fd;
        std::memcpy(s.ubc_mask, d.ubc_mask, sizeof(s.ubc_mask));
        s.cold_mm_base = d.cold_mm_base;
        s.cold_mm_len = d.cold_mm_len;
        std::memcpy(s.cold_file_off, d.cold_file_off, sizeof(s.cold_file_off));
        std::memcpy(s.cold_nbytes, d.cold_nbytes, sizeof(s.cold_nbytes));
        std::memcpy(s.cold_layout, d.cold_layout, sizeof(s.cold_layout));

        if (!s.has_dyn_pool) {
            s.hot_gu_codes = ctx->wrap(d.hot_gu_codes, false);
            s.hot_gu_scales = ctx->wrap(d.hot_gu_scales, false);
            s.hot_gu_coff = ctx->wrap(d.hot_gu_coff, false);
            s.hot_gu_soff = ctx->wrap(d.hot_gu_soff, false);
            s.hot_dn_codes = ctx->wrap(d.hot_dn_codes, false);
            s.hot_dn_scales = ctx->wrap(d.hot_dn_scales, false);
            s.hot_dn_coff = ctx->wrap(d.hot_dn_coff, false);
            s.hot_dn_soff = ctx->wrap(d.hot_dn_soff, false);
            s.hot_sign_bits = ctx->wrap(d.hot_sign_bits, false);
            s.hot_sign_offs = ctx->wrap(d.hot_sign_offs, false);
        } else {
            s.pool_words = ctx->wrap_fresh(d.pool_words, false);
            if (s.pool_words.buf) ctx->ensure_resident_static(s.pool_words.buf);
            s.pool_gu_coff = ctx->wrap(d.pool_gu_coff, false);
            s.pool_gu_soff = ctx->wrap(d.pool_gu_soff, false);
            s.pool_dn_coff = ctx->wrap(d.pool_dn_coff, false);
            s.pool_dn_soff = ctx->wrap(d.pool_dn_soff, false);
            s.pool_sign_off = ctx->wrap(d.pool_sign_off, false);
            if (!s.pool_words.buf || !s.pool_gu_coff.buf || !s.pool_sign_off.buf) return false;
            s.pool_u8 = (uint8_t *)(uintptr_t)d.pool_words.ptr;
            s.pool_gu_coff_p = (uint32_t *)(uintptr_t)d.pool_gu_coff.ptr;
            s.pool_gu_soff_p = (uint32_t *)(uintptr_t)d.pool_gu_soff.ptr;
            s.pool_dn_coff_p = (uint32_t *)(uintptr_t)d.pool_dn_coff.ptr;
            s.pool_dn_soff_p = (uint32_t *)(uintptr_t)d.pool_dn_soff.ptr;
            s.pool_sign_off_p = (uint32_t *)(uintptr_t)d.pool_sign_off.ptr;
            s.n_slots = d.pool_n_slots;
            s.n_buckets = d.pool_n_buckets;
            s.bucket_starts.assign(d.pool_bucket_starts, d.pool_bucket_starts + s.n_buckets);
            s.slot_byte_off.assign(d.pool_slot_byte_off, d.pool_slot_byte_off + s.n_slots);
            std::memcpy(s.min_bucket, d.pool_min_bucket, sizeof(s.min_bucket));
            std::memcpy(s.resident_slot, d.pool_resident_slot, sizeof(s.resident_slot));
            s.slot_experts.assign(d.pool_slot_experts, d.pool_slot_experts + s.n_slots);
            s.slot_ticks.assign(d.pool_slot_ticks, d.pool_slot_ticks + s.n_slots);
            s.tick = d.pool_tick;
            s.resident_count = 0;
            for (uint32_t i = 0u; i < s.n_slots; ++i) {
                if (s.slot_experts[i] >= 0) s.resident_count++;
            }
            s.hits = s.misses = s.evictions = 0;
        }
        return true;
    }

    void encode_split_moe_pass(
        LamqMtl4Pass &pass,
        id<MTLBuffer> sb,
        id<MTLBuffer> meta_buf,
        size_t plan_off,
        size_t sub_slots_off,
        size_t sub_eids_off,
        const Q4SplitPlanCounts &counts,
        const LamqBufRef &gu_codes,
        const LamqBufRef &gu_scales,
        const LamqBufRef &gu_coff,
        const LamqBufRef &gu_soff,
        const LamqBufRef *gu_luts,
        const LamqBufRef &dn_codes,
        const LamqBufRef &dn_scales,
        const LamqBufRef &dn_coff,
        const LamqBufRef &dn_soff,
        const LamqBufRef *dn_luts,
        const LamqBufRef &sign_bits,
        const LamqBufRef &sign_offs
    ) const {
        if (counts.n_sub == 0u) return;
        bool gu_any = false;
        for (uint32_t k = 0u; k < 3u; ++k) {
            const uint32_t c1 = counts.cnt[k];
            const uint32_t cm = counts.cnt[6u + k];
            if (c1 == 0u && cm == 0u) continue;
            if (gu_any && k < 2u) pass.barrier();
            if (c1 > 0u) {
                pass.set_pso(p_moe_gu_t1[k]);
                pass.set_buf(0, sb, scr.xr_gu);
                pass.set_buf(1, gu_codes);
                pass.set_buf(2, gu_scales);
                pass.set_buf(3, gu_coff);
                pass.set_buf(4, gu_soff);
                pass.set_buf(5, gu_luts[4u + k]);
                pass.set_buf(6, meta_buf, plan_off + (NSUInteger)k * 1024u);
                pass.set_buf(7, sb, scr.gu_out);
                pass.dispatch_tgs(MTLSizeMake((NSUInteger)c1 * 16u, 1, 1), MTLSizeMake(256, 1, 1));
            }
            if (cm > 0u) {
                pass.set_pso(p_moe_gu_g[k]);
                pass.set_buf(0, sb, scr.xr_gu);
                pass.set_buf(1, gu_codes);
                pass.set_buf(2, gu_scales);
                pass.set_buf(3, gu_coff);
                pass.set_buf(4, gu_soff);
                pass.set_buf(5, gu_luts[4u + k]);
                pass.set_buf(6, meta_buf, plan_off + (NSUInteger)(6u + k) * 1024u);
                pass.set_buf(7, sb, scr.gu_out);
                pass.dispatch_tgs(MTLSizeMake((NSUInteger)cm * 64u, 1, 1), MTLSizeMake(256, 1, 1));
            }
            gu_any = true;
        }
        pass.barrier();

        pass.set_pso(p_swiglu_rht512_bits_sub);
        pass.set_buf(0, sb, scr.gu_out);
        pass.set_buf(1, sign_bits);
        pass.set_buf(2, sign_offs);
        pass.set_buf(3, meta_buf, sub_slots_off);
        pass.set_buf(4, meta_buf, sub_eids_off);
        pass.set_buf(5, sb, scr.xr_dn);
        pass.dispatch_tgs(MTLSizeMake(counts.n_sub, 1, 1), MTLSizeMake(256, 1, 1));
        pass.barrier();

        bool dn_any = false;
        for (uint32_t k = 0u; k < 3u; ++k) {
            const uint32_t c1 = counts.cnt[3u + k];
            const uint32_t cm = counts.cnt[9u + k];
            if (c1 == 0u && cm == 0u) continue;
            if (dn_any && k < 2u) pass.barrier();
            if (c1 > 0u) {
                pass.set_pso(p_moe_dn_t1[k]);
                pass.set_buf(0, sb, scr.xr_dn);
                pass.set_buf(1, dn_codes);
                pass.set_buf(2, dn_scales);
                pass.set_buf(3, dn_coff);
                pass.set_buf(4, dn_soff);
                pass.set_buf(5, dn_luts[4u + k]);
                pass.set_buf(6, meta_buf, plan_off + (NSUInteger)(3u + k) * 1024u);
                pass.set_buf(7, sb, scr.dn_out);
                pass.dispatch_tgs(MTLSizeMake((NSUInteger)c1 * 16u, 1, 1), MTLSizeMake(256, 1, 1));
            }
            if (cm > 0u) {
                pass.set_pso(p_moe_dn_g[k]);
                pass.set_buf(0, sb, scr.xr_dn);
                pass.set_buf(1, dn_codes);
                pass.set_buf(2, dn_scales);
                pass.set_buf(3, dn_coff);
                pass.set_buf(4, dn_soff);
                pass.set_buf(5, dn_luts[4u + k]);
                pass.set_buf(6, meta_buf, plan_off + (NSUInteger)(9u + k) * 1024u);
                pass.set_buf(7, sb, scr.dn_out);
                pass.dispatch_tgs(MTLSizeMake((NSUInteger)cm * 64u, 1, 1), MTLSizeMake(256, 1, 1));
            }
            dn_any = true;
        }
    }

    LamqBufRef wrap_opt(LamqPtrView v, bool fresh, std::vector<id<MTLBuffer>> *reg) {
        LamqBufRef r = fresh ? ctx->wrap_fresh(v, reg == nullptr) : ctx->wrap(v, false);
        if (reg && r.buf) track_drafter_buf(reg, r.buf);
        return r;
    }

    Q4BoundLinear bind_linear(const Q4LinearDesc &d, bool fresh = false, std::vector<id<MTLBuffer>> *reg = nullptr) {
        Q4BoundLinear b;
        b.kind = d.kind;
        b.M = d.M; b.K = d.K; b.aux = d.aux;
        b.w0 = wrap_opt(d.w0, fresh, reg);
        b.w1 = wrap_opt(d.w1, fresh, reg);
        b.w2 = wrap_opt(d.w2, fresh, reg);
        b.w3 = wrap_opt(d.w3, fresh, reg);
        return b;
    }

    Q4BoundHC bind_hc(const Q4HCDesc &d, bool fresh = false, std::vector<id<MTLBuffer>> *reg = nullptr) {
        Q4BoundHC b;
        b.hc_norm = wrap_opt(d.hc_norm, fresh, reg);
        b.dn = bind_linear(d.dn, fresh, reg);
        b.up = bind_linear(d.up, fresh, reg);
        b.down_m = d.down_m;
        b.use_combine = d.use_combine;
        b.separate_inject = d.separate_inject;
        if (d.separate_inject) b.block_inject = wrap_opt(d.block_inject, fresh, reg);
        return b;
    }

    bool bind_moe_side(const Q4MoESideDesc &d, Q4BoundMoESide &b, bool fresh = false, std::vector<id<MTLBuffer>> *reg = nullptr) {
        auto wrap_slab = [&](LamqPtrView v) {
            if (!d.file_backed) return wrap_opt(v, fresh, reg);
            if (!fresh) return ctx->wrap(v, false, true);
            // Replaceable MTP mappings must never enter the target's static address cache.
            auto r = ctx->wrap_fresh(v, false);
            if (r.buf) {
                ctx->ensure_resident_file(r.buf);
                if (reg) reg->push_back(r.buf);
            }
            return r;
        };
        b.codes = wrap_slab(d.codes);
        b.scales = wrap_slab(d.scales);
        b.exp_fid = wrap_opt(d.exp_fid, fresh, reg);
        b.kern_fid = wrap_opt(d.kern_fid, fresh, reg);
        b.exp_code_off = wrap_opt(d.exp_code_off, fresh, reg);
        b.exp_scale_off = wrap_opt(d.exp_scale_off, fresh, reg);
        for (int i = 0; i < 7; ++i) b.luts[i] = wrap_opt(d.luts[i], fresh, reg);
        b.m_rows = d.m_rows; b.n_cols = d.n_cols;
        b.sg_t1 = d.sg_t1; b.ntg_t1 = d.ntg_t1;
        b.sg_grp = d.sg_grp; b.ntg_grp = d.ntg_grp;
        b.plan_cap = d.plan_cap;
        b.f456_mask = d.f456_mask;
        b.pso_t1 = d.kname_t1 ? ctx->pso(d.kname_t1) : nil;
        b.pso_grp = d.kname_grp ? ctx->pso(d.kname_grp) : nil;
        b.pso_plan = (d.kname_plan && d.kname_plan[0]) ? ctx->pso(d.kname_plan) : nil;
        return b.codes.buf && b.scales.buf && (b.f456_mask != 0u || (b.pso_t1 && b.pso_grp));
    }

    bool use_qsa_screen(uint32_t T, uint32_t n, uint32_t keep) const {
        return keep == 512u && n >= 16384u && n <= 131072u && (n >= 32768u || T >= 4u)
            && p_qsa_pack && p_qsa_screen && p_qsa_bound && p_qsa_rescore
            && p_qsa_bound.maxTotalThreadsPerThreadgroup >= 512u
            && p_qsa_top512.maxTotalThreadsPerThreadgroup >= 512u;
    }

    bool encode_qsa_score(
        LamqMtl4Pass &pass, const Q4Dims &cfg, const LamqBufRef &iq,
        const LamqBufRef &keys, const LamqBufRef &scores, id<MTLBuffer> sb, Q4ScreenKeys *index
    ) const {
        const bool screen = index && index->prepare(ctx, keys, cfg.c);
        if (screen) {
            const uint32_t first = std::min(index->valid, cfg.c);
            const uint32_t rows = std::max(cfg.c - first, cfg.a * 4u);
            pass.set_pso(p_qsa_pack);
            pass.set_buf(0, iq);
            pass.set_buf(1, keys);
            pass.set_buf(2, index->buf, 0);
            pass.set_buf(3, index->buf, index->capacity * 128u);
            pass.set_buf(4, sb, scr.lse_part);
            pass.set_bytes(5, &cfg, sizeof(cfg));
            pass.set_bytes(6, &first, sizeof(first));
            dispatch_tgs(pass, MTLSizeMake((rows + 3u) / 4u, 1, 1), MTLSizeMake(128, 1, 1));
            pass.barrier();
            index->valid = cfg.c;
        }
        pass.set_pso(screen ? p_qsa_screen : p_qsa_score);
        pass.set_buf(0, iq);
        if (screen) pass.set_buf(1, index->buf, 0);
        else pass.set_buf(1, keys);
        pass.set_buf(2, scores);
        pass.set_bytes(3, &cfg, sizeof(cfg));
        if (!screen) {
            dispatch_tgs(pass, MTLSizeMake((cfg.c + 31u) / 32u, 1, 1), MTLSizeMake(256, 1, 1), true);
            return false;
        }
        // Before SDPA its partial outputs hold query norms and up to 8192 peaks per row.
        pass.set_buf(4, index->buf, index->capacity * 128u);
        pass.set_buf(5, sb, scr.o_part);
        pass.set_buf(6, sb, scr.lse_part);
        const NSUInteger blocks = (cfg.c + 127u) / 128u;
        dispatch_tgs(pass, MTLSizeMake(blocks, (cfg.a + 1u) / 2u, 1), MTLSizeMake(128, 1, 1));
        pass.barrier();
        pass.set_pso(p_qsa_bound);
        pass.set_buf(0, sb, scr.o_part);
        pass.set_bytes(1, &cfg, sizeof(cfg));
        pass.set_buf(2, sb, scr.group_ids);
        dispatch_tgs(pass, MTLSizeMake(cfg.a, 1, 1), MTLSizeMake(512, 1, 1));
        pass.barrier();
        pass.set_pso(p_qsa_rescore);
        pass.set_buf(0, iq);
        pass.set_buf(1, keys);
        pass.set_buf(2, scores);
        pass.set_bytes(3, &cfg, sizeof(cfg));
        pass.set_buf(4, sb, scr.group_ids);
        pass.set_buf(5, sb, scr.o_part);
        dispatch_tgs(pass, MTLSizeMake(blocks, cfg.a, 1), MTLSizeMake(128, 1, 1));
        return true;
    }

    void encode_qsa_topk(
        LamqMtl4Pass &pass, uint32_t T, uint32_t n, uint32_t keep,
        const LamqBufRef &scores, const LamqBufRef &ids, id<MTLBuffer> sb, bool have_peaks = false
    ) const {
        const Q4Dims cfg{T, n, keep, have_peaks ? 1u : 0u};
        if (keep == 512u && n > 2048u && n <= 131072u && p_qsa_top512.maxTotalThreadsPerThreadgroup >= 512u) {
            // Reuse o_part for up to 8192 block maxima and 4096 candidate masks per row.
            if (n > 8192u && !have_peaks) {
                pass.set_pso(p_qsa_peaks);
                pass.set_buf(0, scores);
                pass.set_buf(1, sb, scr.o_part);
                pass.set_bytes(2, &cfg, sizeof(cfg));
                dispatch_tgs(pass, MTLSizeMake((n + 2047u) / 2048u, T, 1), MTLSizeMake(128, 1, 1));
                pass.barrier();
            }
            pass.set_pso(p_qsa_top512);
            pass.set_buf(0, scores);
            pass.set_buf(1, sb, scr.o_part);
            pass.set_buf(2, ids);
            pass.set_bytes(3, &cfg, sizeof(cfg));
            dispatch_tgs(pass, MTLSizeMake(T, 1, 1), MTLSizeMake(512, 1, 1));
        } else {
            pass.set_pso(p_qsa_topk);
            pass.set_buf(0, scores);
            pass.set_buf(1, ids);
            pass.set_bytes(2, &cfg, sizeof(cfg));
            dispatch_tgs(pass, MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
        }
    }

    void encode_qsa_index(
        LamqMtl4Pass &pass, id<MTLBuffer> sb, const LamqBufRef &keys,
        const Q4Dims &cfg, uint32_t keep, Q4ScreenKeys *index = nullptr
    ) const {
        const LamqBufRef scores{sb, scr.qsa_scores, (NSUInteger)cfg.a * cfg.c * 4u};
        const bool screen = encode_qsa_score(pass, cfg, {sb, scr.iq_rot, cfg.a * 1024u}, keys, scores, sb,
            use_qsa_screen(cfg.a, cfg.c, keep) ? index : nullptr);
        pass.barrier();
        encode_qsa_topk(pass, cfg.a, cfg.c, keep, scores, {sb, scr.group_ids, cfg.a * keep * 4u}, sb, screen);
        pass.barrier();
    }

    void encode_linear(
        LamqMtl4Pass &pass,
        const Q4BoundLinear &lin,
        uint32_t T,
        id<MTLBuffer> x_buf, NSUInteger x_off,
        id<MTLBuffer> y_buf, NSUInteger y_off
    ) const {
        Q4Dims dims{T, lin.M, lin.K, lin.aux};
        // Keep the affine GEMV for the small verification tiles on M6.
        if (ctx->supports_metal4 && lin.kind == Q4_LIN_Q5 && T >= nax8_q5_min_T && lin.M >= 1024u && lin.K >= 512u && (lin.K & 63u) == 0u) {
            id<MTLComputePipelineState> st = (T <= 8u) ? p_nax8_q5_bn32 : p_nax_q5_bn32;
            if (st != nil) {
                pass.set_pso(st);
                pass.set_buf(0, x_buf, x_off);
                pass.set_buf(1, lin.w0);
                pass.set_buf(2, lin.w1);
                pass.set_buf(3, lin.w2);
                pass.set_buf(4, y_buf, y_off);
                pass.set_bytes(5, &dims, sizeof(dims));
                this->dispatch_tgs(pass, MTLSizeMake((lin.M + 31u) / 32u, (T <= 8u) ? 1u : ((T + 15u) / 16u), 1), MTLSizeMake(128, 1, 1));
                return;
            }
        }
        if (ctx->supports_metal4 && lin.kind == Q4_LIN_Q6 && ((T >= nax8_q6_min_T && T <= 8u && lin.M >= 4096u) || (T >= 9u && lin.M >= 1024u)) &&
            lin.K >= 512u && (lin.K & 63u) == 0u) {
            id<MTLComputePipelineState> st = (T <= 8u) ? p_nax8_q6_bn32 : p_nax_q6_bn32;
            if (st != nil) {
                pass.set_pso(st);
                pass.set_buf(0, x_buf, x_off);
                pass.set_buf(1, lin.w0);
                pass.set_buf(2, lin.w1);
                pass.set_buf(3, lin.w2);
                pass.set_buf(4, y_buf, y_off);
                pass.set_bytes(5, &dims, sizeof(dims));
                this->dispatch_tgs(pass, MTLSizeMake((lin.M + 31u) / 32u, (T <= 8u) ? 1u : ((T + 15u) / 16u), 1), MTLSizeMake(128, 1, 1));
                return;
            }
        }
        if (ctx->supports_metal4 && T >= nax8_min_T && lin.M >= 1024u && lin.K >= 512u && (lin.K & 63u) == 0u) {
            const bool use8 = (T <= 8u);
            const NSUInteger ty = use8 ? ((T + 7u) / 8u) : ((T + 15u) / 16u);
            id<MTLComputePipelineState> st_q8 = use8 ? p_nax8_q8 : p_nax_q8;
            id<MTLComputePipelineState> st_q6 = use8 ? ((p_nax8_q6_bn32 != nil && lin.M >= 4096u) ? p_nax8_q6_bn32 : p_nax8_q6) : (p_nax_q6_bn32 != nil ? p_nax_q6_bn32 : p_nax_q6);
            id<MTLComputePipelineState> st_q5 = use8 ? (p_nax8_q5_bn32 != nil ? p_nax8_q5_bn32 : p_nax8_q5) : (p_nax_q5_bn32 != nil ? p_nax_q5_bn32 : p_nax_q5);
            id<MTLComputePipelineState> st_q4 = use8 ? p_nax8_q4 : p_nax_q4;
            id<MTLComputePipelineState> st_bf = use8 ? p_nax8_bf16 : p_nax_bf16;
            if (lin.kind == Q4_LIN_Q8 && st_q8 != nil) {
                pass.set_pso(st_q8);
                pass.set_buf(0, x_buf, x_off);
                pass.set_buf(1, lin.w0);
                pass.set_buf(2, lin.w1);
                pass.set_buf(3, lin.w2);
                pass.set_buf(4, y_buf, y_off);
                pass.set_bytes(5, &dims, sizeof(dims));
                this->dispatch_tgs(pass, MTLSizeMake((lin.M + 63u) / 64u, ty, 1), MTLSizeMake(128, 1, 1));
                return;
            }
            if (lin.kind == Q4_LIN_Q6 && st_q6 != nil) {
                const bool use_bn32 = (st_q6 == p_nax8_q6_bn32 || st_q6 == p_nax_q6_bn32);
                pass.set_pso(st_q6);
                pass.set_buf(0, x_buf, x_off);
                pass.set_buf(1, lin.w0);
                pass.set_buf(2, lin.w1);
                pass.set_buf(3, lin.w2);
                pass.set_buf(4, y_buf, y_off);
                pass.set_bytes(5, &dims, sizeof(dims));
                this->dispatch_tgs(pass, MTLSizeMake(use_bn32 ? ((lin.M + 31u) / 32u) : ((lin.M + 63u) / 64u), ty, 1), MTLSizeMake(128, 1, 1));
                return;
            }
            if (lin.kind == Q4_LIN_Q5 && T >= nax8_q5_min_T && st_q5 != nil) {
                const bool use_bn32 = (st_q5 == p_nax8_q5_bn32 || st_q5 == p_nax_q5_bn32);
                pass.set_pso(st_q5);
                pass.set_buf(0, x_buf, x_off);
                pass.set_buf(1, lin.w0);
                pass.set_buf(2, lin.w1);
                pass.set_buf(3, lin.w2);
                pass.set_buf(4, y_buf, y_off);
                pass.set_bytes(5, &dims, sizeof(dims));
                this->dispatch_tgs(pass, MTLSizeMake(use_bn32 ? ((lin.M + 31u) / 32u) : ((lin.M + 63u) / 64u), ty, 1), MTLSizeMake(128, 1, 1));
                return;
            }
            if (lin.kind == Q4_LIN_Q4 && st_q4 != nil) {
                pass.set_pso(st_q4);
                pass.set_buf(0, x_buf, x_off);
                pass.set_buf(1, lin.w0);
                pass.set_buf(2, lin.w1);
                pass.set_buf(3, lin.w2);
                pass.set_buf(4, y_buf, y_off);
                pass.set_bytes(5, &dims, sizeof(dims));
                this->dispatch_tgs(pass, MTLSizeMake((lin.M + 63u) / 64u, ty, 1), MTLSizeMake(128, 1, 1));
                return;
            }
            if (lin.kind == Q4_LIN_BF16 && lin.K >= 1024u && st_bf != nil) {
                pass.set_pso(st_bf);
                pass.set_buf(0, x_buf, x_off);
                pass.set_buf(1, lin.w0);
                pass.set_buf(2, y_buf, y_off);
                pass.set_bytes(3, &dims, sizeof(dims));
                this->dispatch_tgs(pass, MTLSizeMake((lin.M + 255u) / 256u, ty, 1), MTLSizeMake(128, 1, 1));
                return;
            }
        }
        const NSUInteger ntg = (lin.M + 7u) / 8u;
        // The 260 x 8192 HC down-projection fits a single wide-K pass.
        const bool wide_hc = lin.kind == Q4_LIN_Q6 && lin.K == 8192u && lin.M <= 512u;
        const uint32_t tile = wide_hc ? 16u : 8u;
        for (uint32_t t0 = 0u; t0 < T; t0 += tile) {
            const uint32_t tc = std::min(tile, T - t0);
            const uint32_t ti = tc - 1u;
            const NSUInteger xo = x_off + (NSUInteger)t0 * lin.K * 2u;
            const NSUInteger yo = y_off + (NSUInteger)t0 * lin.M * 2u;
            Q4Dims dc{tc, lin.M, lin.K, lin.aux};
            if (lin.kind == Q4_LIN_Q8 || lin.kind == Q4_LIN_Q6 || lin.kind == Q4_LIN_Q5 || lin.kind == Q4_LIN_Q4) {
                const bool use_widek_q8 = (lin.kind == Q4_LIN_Q8 && lin.K >= 4096u && (lin.K & 511u) == 0u && lin.M <= 1024u);
                const bool use_widek_q6 = (lin.kind == Q4_LIN_Q6 && lin.K >= 4096u && (lin.K & 511u) == 0u && lin.M <= 2048u);
                // At four or more rows the GDN and QSA output projections
                // benefit from sharing each input vector across two outputs.
                const bool paired_q5 = tc >= 4u && lin.M == 2048u && lin.K == 4096u;
                const bool use_widek_q5 = (lin.kind == Q4_LIN_Q5 && lin.K >= 4096u && (lin.K & 511u) == 0u && lin.M <= 2048u && !paired_q5);
                const bool use_widek_q4 = (lin.kind == Q4_LIN_Q4 && lin.K >= 1024u && (lin.K & 511u) == 0u && p_q4_wk[ti] != nil);
                id<MTLComputePipelineState> st = use_widek_q8 ? p_q8_sk[ti]
                                               : use_widek_q6 ? p_q6_sk[ti]
                                               : use_widek_q5 ? p_q5_sk[ti]
                                               : use_widek_q4 ? p_q4_wk[ti]
                                               : (lin.kind == Q4_LIN_Q8) ? p_q8[ti]
                                               : (lin.kind == Q4_LIN_Q6) ? p_q6[ti]
                                               : (lin.kind == Q4_LIN_Q5) ? p_q5[ti] : p_q4[ti];
                pass.set_pso(st);
                pass.set_buf(0, x_buf, xo);
                pass.set_buf(1, lin.w0);
                pass.set_buf(2, lin.w1);
                pass.set_buf(3, lin.w2);
                pass.set_buf(4, y_buf, yo);
                pass.set_bytes(5, &dc, sizeof(dc));
                // Two SIMD groups improve occupancy on the narrow HC down projection.
                const uint32_t groups = use_widek_q6 && tc >= 4u && lin.K == 8192u && lin.M == 260u ? 2u : 4u;
                const uint32_t blocks = use_widek_q8 || use_widek_q6 || use_widek_q5
                    ? (lin.M + groups - 1u) / groups : ntg;
                this->dispatch_tgs(pass, MTLSizeMake(blocks, 1, 1), MTLSizeMake(32u * groups, 1, 1));
            } else if (lin.kind == Q4_LIN_BF16 || lin.kind == Q4_LIN_FP16) {
                id<MTLComputePipelineState> st = (lin.kind == Q4_LIN_BF16) ? p_bf16[ti] : p_fp16[ti];
                pass.set_pso(st);
                pass.set_buf(0, x_buf, xo);
                pass.set_buf(1, lin.w0);
                pass.set_buf(2, y_buf, yo);
                pass.set_bytes(3, &dc, sizeof(dc));
                this->dispatch_tgs(pass, MTLSizeMake(ntg, 1, 1), MTLSizeMake(128, 1, 1));
            } else if (lin.kind == Q4_LIN_BF12) {
                pass.set_pso(p_bf12[ti]);
                pass.set_buf(0, x_buf, xo);
                pass.set_buf(1, lin.w0);
                pass.set_buf(2, lin.w1);
                pass.set_buf(3, lin.w2);
                pass.set_buf(4, lin.w3);
                pass.set_buf(5, y_buf, yo);
                pass.set_bytes(6, &dc, sizeof(dc));
                this->dispatch_tgs(pass, MTLSizeMake((lin.M + 7u) / 8u, 1, 1), MTLSizeMake(128, 1, 1));
            }
        }
    }

    void encode_bf16_raw(
        LamqMtl4Pass &pass,
        const LamqBufRef &w_buf,
        uint32_t T,
        uint32_t M,
        uint32_t K,
        id<MTLBuffer> x_buf, NSUInteger x_off,
        id<MTLBuffer> y_buf, NSUInteger y_off
    ) const {
        const NSUInteger ntg = (M + 7u) / 8u;
        for (uint32_t t0 = 0u; t0 < T; t0 += 8u) {
            const uint32_t tc = std::min<uint32_t>(8u, T - t0);
            Q4Dims d{tc, M, K, 0u};
            pass.set_pso(p_bf16[tc - 1u]);
            pass.set_buf(0, x_buf, x_off + (NSUInteger)t0 * K * 2u);
            pass.set_buf(1, w_buf);
            pass.set_buf(2, y_buf, y_off + (NSUInteger)t0 * M * 2u);
            pass.set_bytes(3, &d, sizeof(d));
            this->dispatch_tgs(pass, MTLSizeMake(ntg, 1, 1), MTLSizeMake(128, 1, 1));
        }
    }

    void encode_router(
        LamqMtl4Pass &pass,
        const LamqBufRef &router_w,
        bool is_bf16,
        uint32_t T,
        id<MTLBuffer> x_buf, NSUInteger x_off,
        id<MTLBuffer> y_buf, NSUInteger y_off
    ) const {
        for (uint32_t t0 = 0u; t0 < T; t0 += 8u) {
            const uint32_t tc = std::min<uint32_t>(8u, T - t0);
            pass.set_pso(is_bf16 ? p_router_bf16[tc - 1u] : p_router_f32[tc - 1u]);
            pass.set_buf(0, x_buf, x_off + (NSUInteger)t0 * 2048u * 2u);
            pass.set_buf(1, router_w);
            pass.set_buf(2, y_buf, y_off + (NSUInteger)t0 * 256u * 4u);
            this->dispatch_tgs(pass, MTLSizeMake(64, 1, 1), MTLSizeMake(128, 1, 1));
        }
    }

    void encode_hc(
        LamqMtl4Pass &pass,
        const Q4BoundHC &hc,
        uint32_t T,
        id<MTLBuffer> sb,
        NSUInteger h_norm_off,
        NSUInteger out_mixed_off,
        NSUInteger out_inj_off
    ) const {
        encode_linear(pass, hc.dn, T, sb, h_norm_off, sb, scr.hc_dn);
        if (hc.use_combine && hc.separate_inject) {
            encode_bf16_raw(pass, hc.block_inject, T, 4u, 8192u, sb, h_norm_off, sb, scr.hc_inj_raw);
        }
        pass.barrier();

        if ((hc.up.kind == Q4_LIN_Q8 || hc.up.kind == Q4_LIN_Q6 ||
             (hc.up.kind == Q4_LIN_Q4 && p_hc_upmix_q4[0] != nil)) &&
            hc.down_m == 256u && hc.up.M == 8192u && hc.up.K == 256u && !hc.separate_inject) {
            const NSUInteger ntg = (hc.up.kind == Q4_LIN_Q6 || hc.up.kind == Q4_LIN_Q4) ? 128u : 256u;
            id<MTLComputePipelineState> wide_pso = (hc.up.kind == Q4_LIN_Q4) ? p_hc_upmix_q4_wide
                                                 : (hc.up.kind == Q4_LIN_Q6) ? p_hc_upmix_q6_wide : p_hc_upmix_q8_wide;
            if (T > 8u && wide_pso != nil) {
                Q4Dims cfg{hc.dn.M, hc.use_combine, T, 0u};
                pass.set_pso(wide_pso);
                pass.set_buf(0, sb, scr.hc_dn);
                pass.set_buf(1, hc.up.w0);
                pass.set_buf(2, hc.up.w1);
                pass.set_buf(3, hc.up.w2);
                pass.set_buf(4, sb, h_norm_off);
                pass.set_buf(5, sb, out_mixed_off);
                pass.set_buf(6, sb, out_inj_off);
                pass.set_bytes(7, &cfg, sizeof(cfg));
                this->dispatch_tgs(pass, MTLSizeMake(ntg, 1, 1), MTLSizeMake(128, 1, 1));
                return;
            }
            Q4Dims cfg{hc.dn.M, hc.use_combine, 0u, 0u};
            for (uint32_t t0 = 0u; t0 < T; t0 += 8u) {
                const uint32_t tc = std::min<uint32_t>(8u, T - t0);
                pass.set_pso((hc.up.kind == Q4_LIN_Q4) ? p_hc_upmix_q4[tc - 1u]
                            : (hc.up.kind == Q4_LIN_Q6) ? p_hc_upmix_q6[tc - 1u] : p_hc_upmix_q8[tc - 1u]);
                pass.set_buf(0, sb, scr.hc_dn + (NSUInteger)t0 * hc.dn.M * 2u);
                pass.set_buf(1, hc.up.w0);
                pass.set_buf(2, hc.up.w1);
                pass.set_buf(3, hc.up.w2);
                pass.set_buf(4, sb, h_norm_off + (NSUInteger)t0 * 8192u * 2u);
                pass.set_buf(5, sb, out_mixed_off + (NSUInteger)t0 * 2048u * 2u);
                pass.set_buf(6, sb, out_inj_off + (NSUInteger)t0 * 4u * 2u);
                pass.set_bytes(7, &cfg, sizeof(cfg));
                this->dispatch_tgs(pass, MTLSizeMake(ntg, 1, 1), MTLSizeMake(128, 1, 1));
            }
            return;
        }

        {
            const uint32_t fused_comb = (hc.use_combine && !hc.separate_inject) ? 1u : 0u;
            Q4Dims d{T, hc.down_m, hc.dn.M, fused_comb};
            pass.set_pso(p_hc_silu_inj);
            pass.set_buf(0, sb, scr.hc_dn);
            pass.set_buf(1, sb, scr.hc_mix);
            pass.set_buf(2, sb, out_inj_off);
            pass.set_bytes(3, &d, sizeof(d));
            this->dispatch_tgs(pass, MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
        }
        if (hc.use_combine && hc.separate_inject) {
            Q4Dims d{T * 4u, 0u, 0u, 0u};
            pass.set_pso(p_hc_inj_only);
            pass.set_buf(0, sb, scr.hc_inj_raw);
            pass.set_buf(1, sb, out_inj_off);
            pass.set_bytes(2, &d, sizeof(d));
            this->dispatch_tgs(pass, MTLSizeMake(1, 1, 1), MTLSizeMake(64, 1, 1));
        }
        pass.barrier();

        encode_linear(pass, hc.up, T, sb, scr.hc_mix, sb, scr.hc_up);
        pass.barrier();

        {
            Q4Dims d{T, 0u, 0u, 0u};
            pass.set_pso(p_hc_mix);
            pass.set_buf(0, sb, scr.hc_up);
            pass.set_buf(1, sb, h_norm_off);
            pass.set_buf(2, sb, out_mixed_off);
            pass.set_bytes(3, &d, sizeof(d));
            this->dispatch_tgs(pass, MTLSizeMake(T * 8u, 1, 1), MTLSizeMake(256, 1, 1));
        }
    }

    void encode_moe_f456(
        LamqMtl4Pass &pass,
        const Q4BoundMoESide &side,
        uint32_t T,
        bool is_gu,
        id<MTLBuffer> sb,
        NSUInteger x_off,
        NSUInteger y_off
    ) const {
        const uint32_t slot_base = is_gu ? 0u : 3u;
        pass.set_buf(0, sb, x_off);
        pass.set_buf(1, side.codes);
        pass.set_buf(2, side.scales);
        pass.set_buf(3, side.exp_code_off);
        pass.set_buf(4, side.exp_scale_off);
        pass.set_buf(7, sb, y_off);
        bool dispatched_any = false;
        // Start the wider experts first. Each format writes disjoint output slots.
        for (uint32_t i = 0u; i < 3u; ++i) {
            const uint32_t k = moe_nobar ? 2u - i : i;
            if ((side.f456_mask & (1u << k)) == 0u) continue;
            // Optionally separate the two largest batches of dispatches.
            if (dispatched_any && k < 2u && !moe_nobar) pass.barrier();
            const uint32_t s1 = slot_base + k;
            pass.set_pso(is_gu ? p_moe_gu_t1[k] : p_moe_dn_t1[k]);
            pass.set_buf(5, side.luts[4u + k]);
            pass.set_buf(6, sb, scr.moe_f456_plan + 192u + (NSUInteger)s1 * 2048u);
            if (T == 1u && side.f456_mask == 2u) {
                // Uniform RTR3 uses eight independent single-slot experts.
                dispatch_tgs(pass, MTLSizeMake(128u, 1, 1), MTLSizeMake(256, 1, 1));
            } else {
                pass.dispatch_indirect(sb, scr.moe_f456_plan + (NSUInteger)s1 * 16u, MTLSizeMake(256, 1, 1));
            }
            if (T > 1u) {
                const uint32_t sm = 6u + s1;
                pass.set_pso(is_gu ? p_moe_gu_g[k] : p_moe_dn_g[k]);
                pass.set_buf(6, sb, scr.moe_f456_plan + 192u + (NSUInteger)sm * 2048u);
                pass.dispatch_indirect(sb, scr.moe_f456_plan + (NSUInteger)sm * 16u, MTLSizeMake(256, 1, 1));
            }
            dispatched_any = true;
        }
    }

    void encode_moe_side(
        LamqMtl4Pass &pass,
        const Q4BoundMoESide &side,
        uint32_t T,
        uint32_t x_div,
        id<MTLBuffer> sb,
        NSUInteger x_off,
        NSUInteger eids_or_plan_off,
        NSUInteger y_off,
        uint32_t plan_cap_override = 0u
    ) const {
        const uint32_t n_slots = T * 8u;
        const bool is_t1 = (T == 1u);
        id<MTLComputePipelineState> st = is_t1 ? side.pso_t1 : side.pso_grp;
        const uint32_t sg = is_t1 ? side.sg_t1 : side.sg_grp;
        const uint32_t ntg = is_t1 ? side.ntg_t1 : side.ntg_grp;
        uint32_t meta[4];
        if (is_t1) {
            meta[0] = side.m_rows;
            meta[1] = n_slots;
            meta[2] = x_div;
            meta[3] = ntg;
        } else {
            meta[0] = side.m_rows;
            meta[1] = x_div;
            meta[2] = ntg;
            meta[3] = 1u + (plan_cap_override != 0u ? plan_cap_override : side.plan_cap);
        }
        pass.set_pso(st);
        pass.set_buf(0, sb, x_off);
        pass.set_buf(1, side.codes);
        pass.set_buf(2, side.scales);
        pass.set_buf(3, side.kern_fid);
        pass.set_buf(4, side.exp_code_off);
        pass.set_buf(5, side.exp_scale_off);
        for (int i = 0; i < 7; ++i) {
            pass.set_buf((NSUInteger)(6 + i), side.luts[i]);
        }
        pass.set_buf(13, sb, eids_or_plan_off);
        pass.set_bytes(14, meta, sizeof(meta));
        pass.set_buf(15, sb, y_off);
        this->dispatch_tgs(pass, MTLSizeMake(ntg, 1, 1), MTLSizeMake(sg * 32u, 1, 1));
    }

    // Use the same FP32 group scale and bias calculations for every prefix.
    // Rounding Q6 weights to BF16 before a wide product can change the nucleus.
    void encode_lm_q6(
        LamqMtl4Pass &pass, id<MTLBuffer> sb, NSUInteger hf_off, uint32_t T_lm
    ) const {
        const auto &q = lm_head.pre_q6;
        for (uint32_t t0 = 0u; t0 < T_lm; t0 += 8u) {
            const uint32_t tc = std::min<uint32_t>(8u, T_lm - t0);
            Q4Dims d{tc, q.M, 2048u, 0u};
            pass.set_pso(p_q6_lm[tc - 1u]);
            pass.set_buf(0, sb, hf_off + (NSUInteger)t0 * 2048u * 2u);
            pass.set_buf(1, q.w0);
            pass.set_buf(2, q.w1);
            pass.set_buf(3, q.w2);
            pass.set_buf(4, sb, scr.lm_y1 + (NSUInteger)t0 * q.M * 4u);
            pass.set_bytes(5, &d, sizeof(d));
            dispatch_tgs(pass, MTLSizeMake((q.M + 7u) / 8u, 1, 1), MTLSizeMake(128, 1, 1));
        }
    }

    // Certified 4+1 Pruned LM Head (Target Greedy/Sampled, MTP Sampled, DFlash2 Top-16)
    void encode_cert4p1_pruned(
        LamqMtl4Pass &pass,
        id<MTLBuffer> sb,
        id<MTLBuffer> iob,
        NSUInteger hf_off,
        uint32_t T_lm,
        uint32_t pre_mats,
        uint32_t pre_rows,
        const id<MTLComputePipelineState> *pre_psos,
        const uint32_t *pre_sgs,
        const uint32_t *pre_ntgs,
        uint32_t tail_mats,
        uint32_t tail_rows,
        uint32_t K,
        uint32_t out_mode,
        uint32_t write_q,
        uint32_t map_vocab,
        const float *u_vals,
        const float *fcfg,
        id<MTLBuffer> q_ids_buf,
        NSUInteger q_ids_off,
        id<MTLBuffer> q_probs_buf,
        NSUInteger q_probs_off,
        bool encode_df2_hsel = false,
        bool use_mtp_coarse = false,
        uint32_t out_slot = 0u,
        NSUInteger ovf_off_override = 0u,
        uint32_t prompt_cands_n = 0u,
        Q4ForwardTimer *timer = nullptr
    ) const {
        const auto &bh = lm_head;
        const NSUInteger ovf_off = (ovf_off_override != 0u) ? ovf_off_override : (NSUInteger)io_cert_ovf_off;
        const bool has_coarse = (tail_mats > 0u && tail_rows > 0u);
        const bool has_prompt = (prompt_cands_n > 0u && bh.tail_n_mats > 0u);
        const bool has_tail_work = has_coarse || has_prompt;
        const uint32_t rht_mats = has_prompt ? bh.tail_n_mats : (has_coarse ? tail_mats : 0u);
        const uint32_t seed_cands = has_prompt ? prompt_cands_n : 0u;
        const uint32_t t_mask = (T_lm >= 16u) ? 0xFFFFu : ((1u << T_lm) - 1u);
        const bool use_pre_q6 = (bh.pre_q6.kind == Q4_LIN_Q6 && bh.pre_q6.M == (bh.m0 + pre_rows) && bh.pre_q6.K == 2048u);
        if (use_pre_q6) {
            encode_lm_q6(pass, sb, hf_off, T_lm);
            if (rht_mats > 0u) {
                Q4Dims d{T_lm, 0u, 0u, 0u};
                pass.set_pso(p_rht2048_multi);
                pass.set_buf(0, sb, hf_off);
                pass.set_buf(1, bh.tail_s_in);
                pass.set_buf(2, sb, scr.lm_xr_tail);
                pass.set_bytes(3, &d, sizeof(d));
                this->dispatch_tgs(pass, MTLSizeMake(rht_mats * T_lm, 1, 1), MTLSizeMake(256, 1, 1));
            }
            if (encode_df2_hsel) {
                for (uint32_t t0 = 0u; t0 < T_lm; t0 += 8u) {
                    const uint32_t tc = std::min<uint32_t>(8u, T_lm - t0);
                    Q4Dims d{tc, 256u, 2048u, 0u};
                    pass.set_pso(p_bf16[tc - 1u]);
                    pass.set_buf(0, sb, hf_off + (size_t)t0 * 2048u * 2u);
                    pass.set_buf(1, df2.sel_hidden_proj);
                    pass.set_buf(2, sb, scr.df2_hsel + (size_t)t0 * 256u * 2u);
                    pass.set_bytes(3, &d, sizeof(d));
                    this->dispatch_tgs(pass, MTLSizeMake(32, 1, 1), MTLSizeMake(128, 1, 1));
                }
            }
            pass.barrier();
            if (timer) timer->mark(pass, "cert_projection", true);

            if (has_tail_work) {
                uint32_t xnm[3] = {rht_mats, T_lm, seed_cands};
                pass.set_pso(p_cert_x_norm);
                pass.set_buf(0, sb, scr.lm_xr_tail);
                pass.set_buf(1, sb, scr.cert_x_norm);
                pass.set_buf(2, sb, scr.cert_surv_cnt);
                pass.set_buf(3, iob, ovf_off);
                pass.set_bytes(4, xnm, sizeof(xnm));
                this->dispatch_tgs(pass, MTLSizeMake(std::max<uint32_t>(rht_mats * T_lm, 1u), 1, 1), MTLSizeMake(256, 1, 1));
            }
            if (has_prompt) {
                uint32_t cm_cp[2] = {prompt_cands_n, t_mask};
                pass.set_pso(p_cert_copy_cands);
                pass.set_buf(0, iob, io_mtp_prompt_cands_off);
                pass.set_buf(1, sb, scr.cert_cand_list);
                pass.set_bytes(2, cm_cp, sizeof(cm_cp));
                this->dispatch_tgs(pass, MTLSizeMake((prompt_cands_n + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
            }
            {
                uint32_t pm[5] = {T_lm, 0u, bh.pre_q6.M, K, map_vocab};
                const bool tighten = (out_mode == 2u && fcfg != nullptr && fcfg[0] > 0.0f && (fcfg[1] < 1.0f || fcfg[2] > 0.0f));
                float pfcfg[4] = {
                    fcfg ? fcfg[0] : 1.0f,
                    fcfg ? fcfg[1] : 1.0f,
                    fcfg ? fcfg[2] : 0.0f,
                    tighten ? 1.0f : 0.0f
                };
                pass.set_pso(p_cert_prefix_topk);
                pass.set_buf(0, sb, scr.lm_y0);
                pass.set_buf(1, sb, scr.lm_y1);
                pass.set_buf(2, bh.top_to_vocab);
                pass.set_buf(3, sb, scr.cert_pre_vals);
                pass.set_buf(4, sb, scr.cert_pre_ids);
                pass.set_buf(5, sb, scr.cert_thresh);
                pass.set_bytes(6, pm, sizeof(pm));
                pass.set_bytes(7, pfcfg, sizeof(pfcfg));
                this->dispatch_tgs(pass, MTLSizeMake(T_lm, 1, 1), MTLSizeMake(256, 1, 1));
            }
            pass.barrier();
        } else {
            if (rht_mats > 0u) {
                Q4Dims d{T_lm, 0u, 0u, 0u};
                pass.set_pso(p_rht2048_multi);
                pass.set_buf(0, sb, hf_off);
                pass.set_buf(1, bh.tail_s_in);
                pass.set_buf(2, sb, scr.lm_xr_tail);
                pass.set_bytes(3, &d, sizeof(d));
                this->dispatch_tgs(pass, MTLSizeMake(rht_mats * T_lm, 1, 1), MTLSizeMake(256, 1, 1));
            }
            if (encode_df2_hsel) {
                for (uint32_t t0 = 0u; t0 < T_lm; t0 += 8u) {
                    const uint32_t tc = std::min<uint32_t>(8u, T_lm - t0);
                    Q4Dims d{tc, 256u, 2048u, 0u};
                    pass.set_pso(p_bf16[tc - 1u]);
                    pass.set_buf(0, sb, hf_off + (size_t)t0 * 2048u * 2u);
                    pass.set_buf(1, df2.sel_hidden_proj);
                    pass.set_buf(2, sb, scr.df2_hsel + (size_t)t0 * 256u * 2u);
                    pass.set_bytes(3, &d, sizeof(d));
                    this->dispatch_tgs(pass, MTLSizeMake(32, 1, 1), MTLSizeMake(128, 1, 1));
                }
            }
            for (uint32_t t0 = 0u; t0 < T_lm; t0 += 8u) {
                const uint32_t tc = std::min<uint32_t>(8u, T_lm - t0);
                {
                    Q4Dims d{tc, bh.m0, 2048u, 0u};
                    pass.set_pso(bh.b0_is_bf16 ? p_lm_bf16[tc - 1u] : p_lm_fp16[tc - 1u]);
                    pass.set_buf(0, sb, hf_off + (NSUInteger)t0 * 2048u * 2u);
                    pass.set_buf(1, bh.b0_dense);
                    pass.set_buf(2, sb, scr.lm_y0 + (NSUInteger)t0 * bh.m0 * 4u);
                    pass.set_bytes(3, &d, sizeof(d));
                    this->dispatch_tgs(pass, MTLSizeMake((bh.m0 + 7u) / 8u, 1, 1), MTLSizeMake(128, 1, 1));
                }
                {
                    Q4Dims d{tc, 0u, 0u, 0u};
                    pass.set_pso(p_rht2048_multi);
                    pass.set_buf(0, sb, hf_off + (NSUInteger)t0 * 2048u * 2u);
                    pass.set_buf(1, bh.s_in);
                    pass.set_buf(2, sb, scr.lm_xr);
                    pass.set_bytes(3, &d, sizeof(d));
                    this->dispatch_tgs(pass, MTLSizeMake(pre_mats * tc, 1, 1), MTLSizeMake(256, 1, 1));
                }
                pass.barrier();

                {
                    const uint32_t psg = pre_sgs[tc - 1u], pntg = pre_ntgs[tc - 1u];
                    uint32_t meta[3] = {pre_rows, pre_mats, pntg};
                    pass.set_pso(pre_psos[tc - 1u]);
                    pass.set_buf(0, sb, scr.lm_xr);
                    pass.set_buf(1, bh.codes);
                    pass.set_buf(2, bh.scales);
                    pass.set_buf(3, bh.levels);
                    pass.set_buf(4, bh.dims);
                    for (int i = 0; i < 7; ++i) pass.set_buf((NSUInteger)(5 + i), bh.luts[i]);
                    pass.set_bytes(12, meta, sizeof(meta));
                    pass.set_buf(13, sb, scr.lm_y1 + (NSUInteger)t0 * pre_rows * 4u);
                    this->dispatch_tgs(pass, MTLSizeMake(pntg, 1, 1), MTLSizeMake(psg * 32u, 1, 1));
                }
                if (t0 == 0u && has_tail_work) {
                    uint32_t xnm[3] = {rht_mats, T_lm, seed_cands};
                    pass.set_pso(p_cert_x_norm);
                    pass.set_buf(0, sb, scr.lm_xr_tail);
                    pass.set_buf(1, sb, scr.cert_x_norm);
                    pass.set_buf(2, sb, scr.cert_surv_cnt);
                    pass.set_buf(3, iob, ovf_off);
                    pass.set_bytes(4, xnm, sizeof(xnm));
                    this->dispatch_tgs(pass, MTLSizeMake(std::max<uint32_t>(rht_mats * T_lm, 1u), 1, 1), MTLSizeMake(256, 1, 1));
                }
                if (t0 == 0u && has_prompt) {
                    uint32_t cm_cp[2] = {prompt_cands_n, t_mask};
                    pass.set_pso(p_cert_copy_cands);
                    pass.set_buf(0, iob, io_mtp_prompt_cands_off);
                    pass.set_buf(1, sb, scr.cert_cand_list);
                    pass.set_bytes(2, cm_cp, sizeof(cm_cp));
                    this->dispatch_tgs(pass, MTLSizeMake((prompt_cands_n + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
                }
                pass.barrier();
            }

            if (timer) timer->mark(pass, "cert_projection", true);
            {
                uint32_t pm[5] = {T_lm, bh.m0, pre_rows, K, map_vocab};
                const bool tighten = (out_mode == 2u && fcfg != nullptr && fcfg[0] > 0.0f && (fcfg[1] < 1.0f || fcfg[2] > 0.0f));
                float pfcfg[4] = {
                    fcfg ? fcfg[0] : 1.0f,
                    fcfg ? fcfg[1] : 1.0f,
                    fcfg ? fcfg[2] : 0.0f,
                    tighten ? 1.0f : 0.0f
                };
                pass.set_pso(p_cert_prefix_topk);
                pass.set_buf(0, sb, scr.lm_y0);
                pass.set_buf(1, sb, scr.lm_y1);
                pass.set_buf(2, bh.top_to_vocab);
                pass.set_buf(3, sb, scr.cert_pre_vals);
                pass.set_buf(4, sb, scr.cert_pre_ids);
                pass.set_buf(5, sb, scr.cert_thresh);
                pass.set_bytes(6, pm, sizeof(pm));
                pass.set_bytes(7, pfcfg, sizeof(pfcfg));
                this->dispatch_tgs(pass, MTLSizeMake(T_lm, 1, 1), MTLSizeMake(256, 1, 1));
            }
            pass.barrier();
        }

        if (timer) timer->mark(pass, "cert_prefix");
        if (has_tail_work) {
            constexpr uint32_t CAND_CAP = 262144u;
            if (has_coarse) {
                bool tail_32_aligned = true;
                uint32_t cum_r = 0u;
                for (uint32_t mi = 0u; mi + 1u < tail_mats; ++mi) {
                    cum_r += bh.tail_mat_rows[mi];
                    if ((cum_r & 31u) != 0u) { tail_32_aligned = false; break; }
                }
                id<MTLComputePipelineState> nax_flt = (T_lm <= 8u) ? p_nax8_cert4p1_filter : p_nax16_cert4p1_filter;
                if (use_mtp_coarse && mtp_coarse_hi4 && T_lm >= 1u && T_lm <= 4u && tail_rows >= 4096u &&
                    p_mtp_coarse_filter[T_lm - 1u] != nil && tail_32_aligned) {
                    const uint32_t nk = mtp_coarse_k_steps; // 2 (K=512) or 4 (K=1024)
                    const float scale_k = 8.0f / (float)nk;
                    const float sig_fac = std::sqrt(scale_k - 1.0f) * 0.42f * mtp_coarse_z;
                    uint32_t cm[4] = {tail_rows, tail_mats, CAND_CAP, nk};
                    float cfm[4] = {scale_k, sig_fac, 0.0f, 0.0f};
                    pass.set_pso(p_mtp_coarse_filter[T_lm - 1u]);
                    pass.set_buf(0, sb, scr.lm_xr_tail);
                    pass.set_buf(1, sb, scr.cert_x_norm);
                    pass.set_buf(2, bh.tail_hi4);
                    pass.set_buf(3, bh.tail_scales);
                    pass.set_buf(4, bh.tail_lut32);
                    pass.set_buf(5, bh.tail_mat_ends);
                    pass.set_buf(6, sb, scr.cert_thresh);
                    pass.set_buf(7, sb, scr.cert_cand_list);
                    pass.set_buf(8, sb, scr.cert_surv_cnt);
                    pass.set_buf(9, iob, ovf_off);
                    pass.set_bytes(10, cm, sizeof(cm));
                    pass.set_bytes(11, cfm, sizeof(cfm));
                    const uint32_t c_rows_per_tg = (T_lm <= 2u) ? 32u : 16u;
                    this->dispatch_tgs(pass, MTLSizeMake((tail_rows + c_rows_per_tg - 1u) / c_rows_per_tg, 1, 1), MTLSizeMake(256, 1, 1));
                    pass.barrier();
                } else if (ctx->supports_metal4 && nax_flt != nil && T_lm >= cert_nax_min_T && T_lm <= 16u && tail_32_aligned) {
                    uint32_t flm[4] = {tail_rows, tail_mats, CAND_CAP, T_lm};
                    pass.set_pso(nax_flt);
                    pass.set_buf(0, sb, scr.lm_xr_tail);
                    pass.set_buf(1, sb, scr.cert_x_norm);
                    pass.set_buf(2, bh.tail_hi4);
                    pass.set_buf(3, bh.tail_scales);
                    pass.set_buf(4, bh.tail_r2);
                    pass.set_buf(5, bh.tail_lut32);
                    pass.set_buf(6, bh.tail_mat_ends);
                    pass.set_buf(7, sb, scr.cert_thresh);
                    pass.set_buf(8, sb, scr.cert_cand_list);
                    pass.set_buf(9, sb, scr.cert_surv_cnt);
                    pass.set_buf(10, iob, ovf_off);
                    pass.set_bytes(11, flm, sizeof(flm));
                    this->dispatch_tgs(pass, MTLSizeMake((tail_rows + 31u) / 32u, 1, 1), MTLSizeMake(128, 1, 1));
                    pass.barrier();
                } else {
                    for (uint32_t t0 = 0u; t0 < T_lm; t0 += 8u) {
                        const uint32_t tc = std::min<uint32_t>(8u, T_lm - t0);
                        uint32_t flm[4] = {tail_rows, tail_mats, CAND_CAP, (T_lm << 8u) | t0};
                        pass.set_pso(p_cert_filter[tc - 1u]);
                        pass.set_buf(0, sb, scr.lm_xr_tail);
                        pass.set_buf(1, sb, scr.cert_x_norm);
                        pass.set_buf(2, bh.tail_hi4);
                        pass.set_buf(3, bh.tail_scales);
                        pass.set_buf(4, bh.tail_r2);
                        pass.set_buf(5, bh.tail_lut32);
                        pass.set_buf(6, bh.tail_mat_ends);
                        pass.set_buf(7, sb, scr.cert_thresh);
                        pass.set_buf(8, sb, scr.cert_cand_list);
                        pass.set_buf(9, sb, scr.cert_surv_cnt);
                        pass.set_buf(10, iob, ovf_off);
                        pass.set_bytes(11, flm, sizeof(flm));
                        const uint32_t rows_per_tg = (tc <= 3u) ? 32u : 16u;
                        this->dispatch_tgs(pass, MTLSizeMake((tail_rows + rows_per_tg - 1u) / rows_per_tg, 1, 1), MTLSizeMake(256, 1, 1));
                    }
                    pass.barrier();
                }
            }
            {
                uint32_t prp[1] = {CAND_CAP};
                if (timer) timer->mark(pass, "cert_filter");
                pass.set_pso(p_cert_prep_refine);
                pass.set_buf(0, sb, scr.cert_surv_cnt);
                pass.set_bytes(1, prp, sizeof(prp));
                this->dispatch_tgs(pass, MTLSizeMake(1, 1, 1), MTLSizeMake(1, 1, 1));
                pass.barrier();
            }
            {
                uint32_t rfm[4] = {T_lm, CAND_CAP, bh.m0 + pre_rows, map_vocab};
                pass.set_pso(p_cert_refine);
                pass.set_buf(0, sb, scr.lm_xr_tail);
                pass.set_buf(1, bh.tail_hi4);
                pass.set_buf(2, bh.tail_lo1);
                pass.set_buf(3, bh.tail_scales);
                pass.set_buf(4, bh.tail_lut32);
                pass.set_buf(5, bh.tail_to_vocab);
                pass.set_buf(6, sb, scr.cert_thresh);
                pass.set_buf(7, sb, scr.cert_cand_list);
                pass.set_buf(8, sb, scr.cert_surv_vals);
                pass.set_buf(9, sb, scr.cert_surv_ids);
                pass.set_buf(10, sb, scr.cert_surv_cnt);
                pass.set_buf(11, iob, ovf_off);
                pass.set_bytes(12, rfm, sizeof(rfm));
                pass.dispatch_indirect(sb, scr.cert_surv_cnt + 80u, MTLSizeMake(128, 1, 1));
                pass.barrier();
                if (timer) timer->mark(pass, "cert_refine");
            }
        }

        const uint32_t no_tail_bit = has_tail_work ? 0u : 2u;
        const uint32_t certify = (out_mode == 2u && !use_mtp_coarse) ? 4u : 0u;
        const uint32_t flags = (write_q & 1u) | no_tail_bit | certify | (out_slot << 8u);
        encode_cert_merge(pass, sb, iob, T_lm, K, out_mode, flags, ovf_off, u_vals, fcfg,
                          q_ids_buf, q_ids_off, q_probs_buf, q_probs_off);
    }

    void encode_cert_merge(
        LamqMtl4Pass &pass, id<MTLBuffer> sb, id<MTLBuffer> iob,
        uint32_t T_lm, uint32_t K, uint32_t out_mode, uint32_t flags, NSUInteger ovf_off,
        const float *u_vals, const float *fcfg,
        id<MTLBuffer> q_ids_buf, NSUInteger q_ids_off, id<MTLBuffer> q_probs_buf, NSUInteger q_probs_off
    ) const {
        const uint32_t mm[4] = {T_lm, K, out_mode, flags};
        float dummy_u[16] = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
        float dummy_f[4] = {1.0f, 1.0f, 0.0f, 0.0f};
        pass.set_pso(p_cert_merge);
        pass.set_buf(0, sb, scr.cert_pre_vals);
        pass.set_buf(1, sb, scr.cert_pre_ids);
        pass.set_buf(2, sb, scr.cert_surv_vals);
        pass.set_buf(3, sb, scr.cert_surv_ids);
        pass.set_buf(4, sb, scr.cert_surv_cnt);
        pass.set_buf(5, iob, ovf_off);
        pass.set_bytes(6, u_vals ? u_vals : dummy_u, 16u * sizeof(float));
        pass.set_buf(7, iob, io_amx_ids_off);
        pass.set_buf(8, iob, io_amx_vals_off);
        pass.set_buf(9, iob, io_cert_qcnt_off);
        pass.set_buf(10, q_ids_buf, q_ids_off);
        pass.set_buf(11, q_probs_buf, q_probs_off);
        pass.set_bytes(12, mm, sizeof(mm));
        pass.set_bytes(13, fcfg ? fcfg : dummy_f, 4u * sizeof(float));
        pass.set_buf(14, sb, scr.cert_thresh);
        this->dispatch_tgs(pass, MTLSizeMake(T_lm, 1, 1), MTLSizeMake(256, 1, 1));
    }

    // Rank full logits, including inconclusive certificates. Use the same tie order,
    // inclusive top-p test, uniform draws and sparse output as a certified row.
    // The shared sampler accepts only eight rows and can return a dense sentinel.
    template <typename Args>
    void encode_full_sample(
        LamqMtl4Pass &pass, id<MTLBuffer> sb, id<MTLBuffer> iob,
        const LamqBufRef &logits, uint32_t T, uint32_t V, const Args &args
    ) const {
        const uint32_t K = std::min(args.sample_top_k, V);
        const uint32_t pm[5] = {T, 0u, V, K, 0u};
        const float fcfg[4] = {args.sample_temp, args.sample_top_p, args.sample_min_p, 0.0f};
        pass.barrier();
        pass.set_pso(p_cert_prefix_topk);
        pass.set_buf(0, logits);
        pass.set_buf(1, logits);
        pass.set_buf(2, logits);  // No vocabulary mapping for full logits.
        pass.set_buf(3, sb, scr.cert_pre_vals);
        pass.set_buf(4, sb, scr.cert_pre_ids);
        pass.set_buf(5, sb, scr.cert_thresh);
        pass.set_bytes(6, pm, sizeof(pm));
        pass.set_bytes(7, fcfg, sizeof(fcfg));
        pass.dispatch_tgs(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
        pass.barrier();
        encode_cert_merge(pass, sb, iob, T, K, 2u, 2u | (args.sample_write_q & 1u),
                          io_cert_ovf_off, args.sample_u, fcfg,
                          iob, io_topk_ids_off, iob, io_topk_probs_off);
    }

    // Exact Full 5-Bit LM Head when Cert4p1 tail is bound (direct scatter / draft concat, zero 231K lm_y1 copy!)
    void encode_cert4p1_full(
        LamqMtl4Pass &pass,
        id<MTLBuffer> sb,
        const LamqBufRef &b_logits,
        NSUInteger hf_off,
        uint32_t T_lm,
        uint32_t pre_mats,
        uint32_t pre_rows,
        const id<MTLComputePipelineState> *pre_psos,
        const uint32_t *pre_sgs,
        const uint32_t *pre_ntgs,
        uint32_t tail_mats,
        uint32_t tail_rows,
        uint32_t out_stride,
        uint32_t scatter_vocab
    ) const {
        const auto &bh = lm_head;
        const bool use_pre_q6 = (bh.pre_q6.kind == Q4_LIN_Q6 && bh.pre_q6.M == (bh.m0 + pre_rows) && bh.pre_q6.K == 2048u);
        if (use_pre_q6) {
            encode_lm_q6(pass, sb, hf_off, T_lm);
            pass.barrier();
            {
                uint32_t sm[5] = {T_lm, out_stride, 0u, bh.pre_q6.M, scatter_vocab};
                pass.set_pso(p_cert_scatter_pre);
                pass.set_buf(0, sb, scr.lm_y0);
                pass.set_buf(1, sb, scr.lm_y1);
                pass.set_buf(2, bh.top_to_vocab);
                pass.set_buf(3, b_logits);
                pass.set_bytes(4, sm, sizeof(sm));
                pass.dispatch_tgs(MTLSizeMake((bh.pre_q6.M + 255u) / 256u, T_lm, 1), MTLSizeMake(256, 1, 1));
            }
            if (tail_mats > 0u && tail_rows > 0u) {
                for (uint32_t t0 = 0u; t0 < T_lm; t0 += 8u) {
                    const uint32_t tc = std::min<uint32_t>(8u, T_lm - t0);
                    {
                        Q4Dims d{tc, 0u, 0u, 0u};
                        pass.set_pso(p_rht2048_multi);
                        pass.set_buf(0, sb, hf_off + (NSUInteger)t0 * 2048u * 2u);
                        pass.set_buf(1, bh.tail_s_in);
                        pass.set_buf(2, sb, scr.lm_xr_tail);
                        pass.set_bytes(3, &d, sizeof(d));
                        pass.dispatch_tgs(MTLSizeMake(tail_mats * tc, 1, 1), MTLSizeMake(256, 1, 1));
                    }
                    pass.barrier();
                    uint32_t fm[5] = {tail_rows, tail_mats, out_stride, bh.m0 + pre_rows, scatter_vocab};
                    pass.set_pso(p_cert_full[tc - 1u]);
                    pass.set_buf(0, sb, scr.lm_xr_tail);
                    pass.set_buf(1, bh.tail_hi4);
                    pass.set_buf(2, bh.tail_lo1);
                    pass.set_buf(3, bh.tail_scales);
                    pass.set_buf(4, bh.tail_lut32);
                    pass.set_buf(5, bh.tail_mat_ends);
                    pass.set_buf(6, bh.tail_to_vocab);
                    pass.set_buf(7, b_logits.buf, b_logits.offset + (NSUInteger)t0 * out_stride * 4u);
                    pass.set_bytes(8, fm, sizeof(fm));
                    pass.dispatch_tgs(MTLSizeMake((tail_rows + 15u) / 16u, 1, 1), MTLSizeMake(256, 1, 1));
                    if (t0 + 8u < T_lm) pass.barrier();
                }
            }
            return;
        }
        for (uint32_t t0 = 0u; t0 < T_lm; t0 += 8u) {
            const uint32_t tc = std::min<uint32_t>(8u, T_lm - t0);
            {
                Q4Dims d{tc, bh.m0, 2048u, 0u};
                pass.set_pso(bh.b0_is_bf16 ? p_lm_bf16[tc - 1u] : p_lm_fp16[tc - 1u]);
                pass.set_buf(0, sb, hf_off + (NSUInteger)t0 * 2048u * 2u);
                pass.set_buf(1, bh.b0_dense);
                pass.set_buf(2, sb, scr.lm_y0 + (NSUInteger)t0 * bh.m0 * 4u);
                pass.set_bytes(3, &d, sizeof(d));
                pass.dispatch_tgs(MTLSizeMake((bh.m0 + 7u) / 8u, 1, 1), MTLSizeMake(128, 1, 1));
            }
            {
                Q4Dims d{tc, 0u, 0u, 0u};
                pass.set_pso(p_rht2048_multi);
                pass.set_buf(0, sb, hf_off + (NSUInteger)t0 * 2048u * 2u);
                pass.set_buf(1, bh.s_in);
                pass.set_buf(2, sb, scr.lm_xr);
                pass.set_bytes(3, &d, sizeof(d));
                pass.dispatch_tgs(MTLSizeMake(pre_mats * tc, 1, 1), MTLSizeMake(256, 1, 1));
            }
            if (tail_mats > 0u) {
                Q4Dims d{tc, 0u, 0u, 0u};
                pass.set_pso(p_rht2048_multi);
                pass.set_buf(0, sb, hf_off + (NSUInteger)t0 * 2048u * 2u);
                pass.set_buf(1, bh.tail_s_in);
                pass.set_buf(2, sb, scr.lm_xr_tail);
                pass.set_bytes(3, &d, sizeof(d));
                pass.dispatch_tgs(MTLSizeMake(tail_mats * tc, 1, 1), MTLSizeMake(256, 1, 1));
            }
            pass.barrier();

            {
                const uint32_t psg = pre_sgs[tc - 1u], pntg = pre_ntgs[tc - 1u];
                uint32_t meta[3] = {pre_rows, pre_mats, pntg};
                pass.set_pso(pre_psos[tc - 1u]);
                pass.set_buf(0, sb, scr.lm_xr);
                pass.set_buf(1, bh.codes);
                pass.set_buf(2, bh.scales);
                pass.set_buf(3, bh.levels);
                pass.set_buf(4, bh.dims);
                for (int i = 0; i < 7; ++i) pass.set_buf((NSUInteger)(5 + i), bh.luts[i]);
                pass.set_bytes(12, meta, sizeof(meta));
                pass.set_buf(13, sb, scr.lm_y1 + (NSUInteger)t0 * pre_rows * 4u);
                pass.dispatch_tgs(MTLSizeMake(pntg, 1, 1), MTLSizeMake(psg * 32u, 1, 1));
            }
            if (tail_mats > 0u && tail_rows > 0u) {
                uint32_t fm[5] = {tail_rows, tail_mats, out_stride, bh.m0 + pre_rows, scatter_vocab};
                pass.set_pso(p_cert_full[tc - 1u]);
                pass.set_buf(0, sb, scr.lm_xr_tail);
                pass.set_buf(1, bh.tail_hi4);
                pass.set_buf(2, bh.tail_lo1);
                pass.set_buf(3, bh.tail_scales);
                pass.set_buf(4, bh.tail_lut32);
                pass.set_buf(5, bh.tail_mat_ends);
                pass.set_buf(6, bh.tail_to_vocab);
                pass.set_buf(7, b_logits.buf, b_logits.offset + (NSUInteger)t0 * out_stride * 4u);
                pass.set_bytes(8, fm, sizeof(fm));
                pass.dispatch_tgs(MTLSizeMake((tail_rows + 15u) / 16u, 1, 1), MTLSizeMake(256, 1, 1));
            }
            pass.barrier();
        }

        {
            uint32_t sm[5] = {T_lm, out_stride, bh.m0, pre_rows, scatter_vocab};
            pass.set_pso(p_cert_scatter_pre);
            pass.set_buf(0, sb, scr.lm_y0);
            pass.set_buf(1, sb, scr.lm_y1);
            pass.set_buf(2, bh.top_to_vocab);
            pass.set_buf(3, b_logits);
            pass.set_bytes(4, sm, sizeof(sm));
            pass.dispatch_tgs(MTLSizeMake((bh.m0 + pre_rows + 255u) / 256u, T_lm, 1), MTLSizeMake(256, 1, 1));
        }
    }
};

extern "C" {

Q4NativeEngine *q4_engine_create(
    const char *archive_path,
    const char *common_metal_src,
    const char *qwen4_metal_src,
    char *err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        LamqMetalContext *ctx = lamq_metal_create(archive_path);
        if (!ctx) {
            if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "failed to create Metal context");
            return nullptr;
        }
        if (lamq_metal_compile_source(ctx, "common", common_metal_src, err_buf, err_cap) != 0) {
            lamq_metal_destroy(ctx);
            return nullptr;
        }
        if (lamq_metal_compile_source(ctx, "qwen4", qwen4_metal_src, err_buf, err_cap) != 0) {
            lamq_metal_destroy(ctx);
            return nullptr;
        }
        auto *eng = new Q4NativeEngine();
        eng->ctx = ctx;
        const char *ser_env = std::getenv("LAMQ_Q4_SERIAL");
        eng->use_serial = (ser_env && ser_env[0] == '1');
        const char *ov_env = std::getenv("LAMQ_QWEN4_SPLIT_OVERLAP");
        if (ov_env && ov_env[0] == '0') eng->split_overlap_mode = 0;
        else if (ov_env && ov_env[0] == '1') eng->split_overlap_mode = 1;
        else eng->split_overlap_mode = -1;
        if (!eng->cache_psos()) {
            if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "missing required Qwen4 Metal 4 PSO");
            lamq_metal_destroy(ctx);
            delete eng;
            return nullptr;
        }
        return eng;
    }
}

void q4_engine_destroy(Q4NativeEngine *eng) {
    if (!eng) return;
    @autoreleasepool {
        if (eng->ctx) {
            q4_engine_set_prefill_queue(eng, nullptr);
            for (auto &bl : eng->layers) {
                if (bl.split.pool_words.buf) eng->ctx->remove_resident_static(bl.split.pool_words.buf);
            }
            eng->release_drafter_bufs(eng->mtp_res_bufs);
            eng->release_drafter_bufs(eng->df2_res_bufs);
            if (eng->rb_buf) eng->ctx->remove_resident_static(eng->rb_buf);
            if (eng->io_buf) eng->ctx->remove_resident_static(eng->io_buf);
            if (eng->split_meta_buf) eng->ctx->remove_resident_static(eng->split_meta_buf);
            if (eng->cold_stage_buf) eng->ctx->remove_resident_static(eng->cold_stage_buf);
        }
        eng->rb_buf = nil;
        eng->io_buf = nil;
        eng->split_meta_buf = nil;
        eng->cold_stage_buf = nil;
        if (eng->ctx) lamq_metal_destroy(eng->ctx);
        delete eng;
    }
}

int q4_engine_compile_extra(
    Q4NativeEngine *eng,
    const char *tag,
    const char *metal_src,
    char *err_buf,
    size_t err_cap
) {
    if (!eng || !eng->ctx) return -1;
    return lamq_metal_compile_source(eng->ctx, tag, metal_src, err_buf, err_cap);
}

int q4_engine_save_archive(Q4NativeEngine *eng) {
    if (!eng || !eng->ctx) return -1;
    return lamq_metal_save_archive(eng->ctx);
}

int q4_engine_bind_model(Q4NativeEngine *eng, const Q4ModelDesc *desc) {
    if (!eng || !eng->ctx || !desc || (desc->n_layers > 0u && !desc->layers)) return -1;
    @autoreleasepool {
        eng->n_layers = desc->n_layers;
        eng->indexer_budget = desc->indexer_budget;
        eng->indexer_gs = desc->indexer_gs;
        eng->has_gpu_embed = desc->has_gpu_embed;
        eng->has_gpu_rows = desc->has_gpu_rows;
        eng->is_split = desc->is_split;
        if (desc->has_gpu_embed) {
            eng->embed_dense = eng->ctx->wrap(desc->embed_dense, false);
            if (!eng->embed_dense.buf) return -2;
            if (desc->has_gpu_rows) eng->embed_rows = eng->ctx->wrap(desc->embed_rows, false);
        }
        if (desc->n_layers > 0u) {
            eng->final_mixer = eng->bind_hc(desc->final_mixer);
        }

        // Bind LM Head
        const auto &hd = desc->lm_head;
        auto &bh = eng->lm_head;
        bh.vocab_size = hd.vocab_size;
        bh.m0 = hd.m0;
        bh.m1 = hd.m1;
        bh.n_mats = hd.n_mats;
        bh.b0_is_bf16 = hd.b0_is_bf16;
        bh.b0_dense = eng->ctx->wrap(hd.b0_dense, false);
        bh.s_in = eng->ctx->wrap(hd.s_in, false);
        bh.codes = eng->ctx->wrap(hd.codes, false);
        bh.scales = eng->ctx->wrap(hd.scales, false);
        bh.levels = eng->ctx->wrap(hd.levels, false);
        bh.dims = eng->ctx->wrap(hd.dims, false);
        for (int i = 0; i < 7; ++i) bh.luts[i] = eng->ctx->wrap(hd.luts[i], false);
        bh.inv_perm = eng->ctx->wrap(hd.inv_perm, false);
        for (int i = 0; i < 8; ++i) {
            bh.stage_sg[i] = hd.stage_sg[i];
            bh.stage_ntg[i] = hd.stage_ntg[i];
            const bool has_kn = (hd.stage_kname[i] != nullptr && hd.stage_kname[i][0] != '\0');
            bh.stage_pso[i] = has_kn ? eng->ctx->pso(hd.stage_kname[i]) : nil;
            if ((desc->n_layers > 0u || has_kn || hd.tail_n_mats > 0u) && !bh.stage_pso[i]) return -3;
        }
        if (!bh.b0_dense.buf || !bh.codes.buf || !bh.inv_perm.buf) return -4;

        bh.tail_n_mats = hd.tail_n_mats;
        bh.tail_m = hd.tail_m;
        for (int i = 0; i < 8; ++i) bh.tail_mat_rows[i] = hd.tail_mat_rows[i];
        if (bh.tail_n_mats > 0u) {
            bh.tail_hi4 = eng->ctx->wrap(hd.tail_hi4, false);
            bh.tail_lo1 = eng->ctx->wrap(hd.tail_lo1, false);
            bh.tail_scales = eng->ctx->wrap(hd.tail_scales, false);
            bh.tail_r2 = eng->ctx->wrap(hd.tail_r2, false);
            bh.tail_lut32 = eng->ctx->wrap(hd.tail_lut32, false);
            bh.tail_s_in = eng->ctx->wrap(hd.tail_s_in, false);
            bh.tail_mat_ends = eng->ctx->wrap(hd.tail_mat_ends, false);
            bh.top_to_vocab = eng->ctx->wrap(hd.top_to_vocab, false);
            bh.tail_to_vocab = eng->ctx->wrap(hd.tail_to_vocab, false);
            if (!bh.tail_hi4.buf || !bh.tail_lo1.buf || !bh.tail_scales.buf || !bh.tail_r2.buf ||
                !bh.tail_lut32.buf || !bh.tail_s_in.buf || !bh.tail_mat_ends.buf ||
                !bh.top_to_vocab.buf || !bh.tail_to_vocab.buf) {
                return -4;
            }
        }
        if (hd.pre_q6.kind != Q4_LIN_NONE) {
            bh.pre_q6 = eng->bind_linear(hd.pre_q6);
        } else {
            bh.pre_q6 = Q4BoundLinear{};
        }

        // Bind layers
        eng->layers.clear();
        eng->layers.resize(desc->n_layers);
        eng->n_gdn = eng->n_qsa = eng->n_ple = 0;
        for (uint32_t li = 0; li < desc->n_layers; ++li) {
            const auto &ld = desc->layers[li];
            auto &bl = eng->layers[li];
            bl.layer_idx = ld.layer_idx;
            bl.is_full_attn = ld.is_full_attn;
            bl.has_ple = ld.has_ple;
            bl.gdn_gate_sigmoid = ld.gdn_gate_sigmoid;
            bl.attn_hc = eng->bind_hc(ld.attn_hc);
            bl.mlp_hc = eng->bind_hc(ld.mlp_hc);
            if (ld.has_ple) {
                bl.ple_slot = (int32_t)(eng->n_ple++);
                bl.ple_key_proj = eng->bind_linear(ld.ple_key_proj);
                bl.ple_val_proj = eng->bind_linear(ld.ple_val_proj);
                bl.ple_norm_key = eng->ctx->wrap(ld.ple_norm_key, false);
                bl.ple_norm_query = eng->ctx->wrap(ld.ple_norm_query, false);
                bl.ple_norm_conv = eng->ctx->wrap(ld.ple_norm_conv, false);
                bl.ple_conv_w = eng->ctx->wrap(ld.ple_conv_w, false);
            }
            if (!ld.is_full_attn) {
                bl.gdn_slot = (int32_t)(eng->n_gdn++);
                bl.gdn_qkvz = eng->bind_linear(ld.gdn_qkvz);
                bl.gdn_out_proj = eng->bind_linear(ld.gdn_out_proj);
                bl.gdn_in_proj_ab = eng->ctx->wrap(ld.gdn_in_proj_ab, false);
                bl.gdn_conv_w = eng->ctx->wrap(ld.gdn_conv_w, false);
                bl.gdn_A_exp_neg = eng->ctx->wrap(ld.gdn_A_exp_neg, false);
                bl.gdn_dt_bias = eng->ctx->wrap(ld.gdn_dt_bias, false);
                bl.gdn_norm_w = eng->ctx->wrap(ld.gdn_norm_w, false);
            } else {
                bl.qsa_slot = (int32_t)(eng->n_qsa++);
                bl.qsa_q_proj = eng->bind_linear(ld.qsa_q_proj);
                bl.qsa_o_proj = eng->bind_linear(ld.qsa_o_proj);
                if (ld.qsa_kv_idx_lin.kind != Q4_LIN_NONE) {
                    bl.qsa_kv_idx_lin = eng->bind_linear(ld.qsa_kv_idx_lin);
                    bl.qsa_kv_idx_w = {nil, 0, 0};
                } else {
                    bl.qsa_kv_idx_lin = Q4BoundLinear{};
                    bl.qsa_kv_idx_w = eng->ctx->wrap(ld.qsa_kv_idx_w, false);
                }
                bl.qsa_q_norm = eng->ctx->wrap(ld.qsa_q_norm, false);
                bl.qsa_k_norm = eng->ctx->wrap(ld.qsa_k_norm, false);
                bl.qsa_idx_q_norm = eng->ctx->wrap(ld.qsa_idx_q_norm, false);
                bl.qsa_idx_k_norm = eng->ctx->wrap(ld.qsa_idx_k_norm, false);
            }
            bl.sh_gu = eng->bind_linear(ld.sh_gu);
            bl.sh_dn = eng->bind_linear(ld.sh_dn);
            bl.sh_gate_w = eng->ctx->wrap(ld.sh_gate_w, false);
            bl.router_w = eng->ctx->wrap(ld.router_w, false);
            bl.router_w_bf16 = ld.router_w_bf16;
            bl.gu_s_in = eng->ctx->wrap(ld.gu_s_in, false);
            if (ld.split.is_split) {
                if (!eng->bind_split_layer(ld.split, bl.split)) return -5;
            } else {
                bl.dn_s_in_all = eng->ctx->wrap(ld.dn_s_in_all, false);
                if (!eng->bind_moe_side(ld.gu_side, bl.gu_side)) return -5;
                if (!eng->bind_moe_side(ld.dn_side, bl.dn_side)) return -6;
            }
        }
        if (eng->is_split) {
            if (!eng->ensure_split_meta()) return -7;
        }
        eng->scr.build(2048u, bh.m0, bh.m1, bh.n_mats, bh.tail_n_mats);
        if (!eng->ctx->ensure_scratch(eng->scr.total_bytes)) return -7;
        if (!eng->ensure_io(bh.vocab_size)) return -8;
        eng->qsa_keys.resize(eng->n_qsa + 1u);
        eng->c_gdn_conv.resize(desc->n_layers);
        eng->c_gdn_rec.resize(desc->n_layers);
        eng->c_gdn_alt.resize(desc->n_layers);
        eng->c_ple_conv.resize(desc->n_layers);
        eng->c_kc.resize(desc->n_layers);
        eng->c_ks.resize(desc->n_layers);
        eng->c_kb.resize(desc->n_layers);
        eng->c_vc.resize(desc->n_layers);
        eng->c_vs.resize(desc->n_layers);
        eng->c_vb.resize(desc->n_layers);
        eng->c_qraw.resize(desc->n_layers);
        eng->c_qcmp.resize(desc->n_layers);
        eng->model_bound = true;
        return 0;
    }
}

int q4_engine_sync_split_pool(Q4NativeEngine *eng, const Q4SplitPoolSyncDesc *desc) {
    if (!eng || !eng->model_bound || !desc || desc->layer_idx >= eng->n_layers) return -1;
    @autoreleasepool {
        auto &s = eng->layers[desc->layer_idx].split;
        if (!s.is_split || !s.has_dyn_pool) return -2;
        if (desc->pool_words.ptr != (uint64_t)(uintptr_t)s.pool_u8 ||
            desc->pool_words.nbytes != (uint64_t)s.pool_words.length) {
            if (s.pool_words.buf) {
                eng->ctx->remove_resident_static(s.pool_words.buf);
                s.pool_words = {nil, 0, 0};
                s.pool_u8 = nullptr;
                eng->ctx->flush_static_residency();
            }
            s.pool_words = eng->ctx->wrap_fresh(desc->pool_words, false);
            if (!s.pool_words.buf) return -3;
            eng->ctx->ensure_resident_static(s.pool_words.buf);
            s.pool_u8 = (uint8_t *)(uintptr_t)desc->pool_words.ptr;
        }
        s.pool_gu_coff = eng->ctx->wrap(desc->pool_gu_coff, false);
        s.pool_gu_soff = eng->ctx->wrap(desc->pool_gu_soff, false);
        s.pool_dn_coff = eng->ctx->wrap(desc->pool_dn_coff, false);
        s.pool_dn_soff = eng->ctx->wrap(desc->pool_dn_soff, false);
        s.pool_sign_off = eng->ctx->wrap(desc->pool_sign_off, false);
        s.pool_gu_coff_p = (uint32_t *)(uintptr_t)desc->pool_gu_coff.ptr;
        s.pool_gu_soff_p = (uint32_t *)(uintptr_t)desc->pool_gu_soff.ptr;
        s.pool_dn_coff_p = (uint32_t *)(uintptr_t)desc->pool_dn_coff.ptr;
        s.pool_dn_soff_p = (uint32_t *)(uintptr_t)desc->pool_dn_soff.ptr;
        s.pool_sign_off_p = (uint32_t *)(uintptr_t)desc->pool_sign_off.ptr;
        s.n_slots = desc->pool_n_slots;
        s.n_buckets = desc->pool_n_buckets;
        s.bucket_starts.assign(desc->pool_bucket_starts, desc->pool_bucket_starts + s.n_buckets);
        s.slot_byte_off.assign(desc->pool_slot_byte_off, desc->pool_slot_byte_off + s.n_slots);
        std::memcpy(s.min_bucket, desc->pool_min_bucket, sizeof(s.min_bucket));
        std::memcpy(s.resident_slot, desc->pool_resident_slot, sizeof(s.resident_slot));
        s.slot_experts.assign(desc->pool_slot_experts, desc->pool_slot_experts + s.n_slots);
        s.slot_ticks.assign(desc->pool_slot_ticks, desc->pool_slot_ticks + s.n_slots);
        s.tick = desc->pool_tick;
        s.resident_count = 0;
        for (uint32_t i = 0u; i < s.n_slots; ++i) {
            if (s.slot_experts[i] >= 0) s.resident_count++;
        }
        s.cold_dir_fd = desc->cold_dir_fd;
        s.cold_ubc_fd = desc->cold_ubc_fd;
        std::memcpy(s.ubc_mask, desc->ubc_mask, sizeof(s.ubc_mask));
        return 0;
    }
}

int q4_engine_release_split_pools(Q4NativeEngine *eng) {
    if (!eng || !eng->model_bound) return -1;
    @autoreleasepool {
        for (uint32_t li = 0u; li < eng->n_layers; ++li) {
            auto &s = eng->layers[li].split;
            if (!s.is_split || !s.has_dyn_pool) continue;
            if (s.pool_words.buf) {
                eng->ctx->remove_resident_static(s.pool_words.buf);
                s.pool_words = {nil, 0, 0};
                s.pool_u8 = nullptr;
            }
        }
        eng->ctx->flush_static_residency();
        return 0;
    }
}

int q4_engine_export_split_pool(Q4NativeEngine *eng, uint32_t layer_idx, Q4SplitPoolExportDesc *out) {
    if (!eng || !eng->model_bound || layer_idx >= eng->n_layers || !out) return -1;
    auto &s = eng->layers[layer_idx].split;
    if (!s.is_split || !s.has_dyn_pool) return -2;
    std::memcpy(out->resident_slot, s.resident_slot, sizeof(s.resident_slot));
    if (out->slot_experts && s.n_slots > 0u) {
        std::memcpy(out->slot_experts, s.slot_experts.data(), (size_t)s.n_slots * sizeof(int32_t));
    }
    if (out->slot_ticks && s.n_slots > 0u) {
        std::memcpy(out->slot_ticks, s.slot_ticks.data(), (size_t)s.n_slots * sizeof(int64_t));
    }
    out->tick = s.tick;
    out->hits = s.hits;
    out->misses = s.misses;
    out->evictions = s.evictions;
    out->resident_count = s.resident_count;
    s.hits = s.misses = s.evictions = 0;
    return 0;
}

int q4_engine_split_pool_counters(Q4NativeEngine *eng, uint32_t layer_idx, Q4SplitPoolCounters *out) {
    if (!eng || !eng->model_bound || layer_idx >= eng->n_layers || !out) return -1;
    const auto &s = eng->layers[layer_idx].split;
    if (!s.is_split || !s.has_dyn_pool) return -2;
    out->hits = s.hits;
    out->misses = s.misses;
    out->evictions = s.evictions;
    out->resident_count = s.resident_count;
    return 0;
}

int q4_engine_update_routers(Q4NativeEngine *eng, const LamqPtrView *router_w, const int32_t *router_bf16, uint32_t n_layers) {
    if (!eng || !eng->model_bound || !router_w || !router_bf16 || n_layers != eng->n_layers) return -1;
    @autoreleasepool {
        for (uint32_t li = 0u; li < n_layers; ++li) {
            auto &bl = eng->layers[li];
            bl.router_w = eng->ctx->wrap(router_w[li], false);
            if (!bl.router_w.buf) return -2;
            bl.router_w_bf16 = router_bf16[li];
        }
        return 0;
    }
}

int q4_engine_set_split_ubc(Q4NativeEngine *eng, uint32_t layer_idx, int32_t dir_fd, int32_t ubc_fd, const uint64_t ubc_mask[4]) {
    if (!eng || !eng->model_bound || layer_idx >= eng->n_layers || !ubc_mask) return -1;
    auto &s = eng->layers[layer_idx].split;
    if (!s.is_split) return -2;
    s.cold_dir_fd = dir_fd;
    s.cold_ubc_fd = ubc_fd;
    std::memcpy(s.ubc_mask, ubc_mask, sizeof(s.ubc_mask));
    return 0;
}

void *q4_engine_io_logits_ptr(Q4NativeEngine *eng) {
    if (!eng || !eng->io_buf) return nullptr;
    return (uint8_t *)[eng->io_buf contents] + eng->io_logits_off;
}

void *q4_engine_io_wide_ptr(Q4NativeEngine *eng) {
    if (!eng || !eng->io_buf) return nullptr;
    return (uint8_t *)[eng->io_buf contents] + eng->io_wide_off;
}

void *q4_engine_io_final_ptr(Q4NativeEngine *eng) {
    if (!eng || !eng->io_buf) return nullptr;
    return (uint8_t *)[eng->io_buf contents] + eng->io_final_off;
}

void *q4_engine_io_aux_ptr(Q4NativeEngine *eng, uint32_t n_slots) {
    if (!eng || !eng->io_buf || n_slots > 16u) return nullptr;
    return (uint8_t *)[eng->io_buf contents] + eng->io_aux_off;
}

void *q4_engine_io_topk_ids_ptr(Q4NativeEngine *eng) {
    if (!eng || !eng->io_buf) return nullptr;
    return (uint8_t *)[eng->io_buf contents] + eng->io_topk_ids_off;
}

void *q4_engine_io_topk_probs_ptr(Q4NativeEngine *eng) {
    if (!eng || !eng->io_buf) return nullptr;
    return (uint8_t *)[eng->io_buf contents] + eng->io_topk_probs_off;
}

void *q4_engine_io_mtp_anchor_qr_ptr(Q4NativeEngine *eng) {
    if (!eng || !eng->io_buf) return nullptr;
    return (uint8_t *)[eng->io_buf contents] + eng->io_mtp_anchor_qr_off;
}

int q4_engine_forward(Q4NativeEngine *eng, const Q4CacheDesc *cache, Q4ForwardArgs *args) {
    if (!eng || !eng->model_bound || eng->n_layers == 0u || !cache || !args) return -1;
    const uint32_t T = args->T;
    if (T == 0u || T > 16u) return -2;
    const int kv_idx_mode = (cache->kv_bits == 0u) ? 0 : (cache->kv_bits == 8u ? 1 : (cache->kv_bits == 4u ? 2 : -1));
    if (kv_idx_mode < 0) return -3;

    @autoreleasepool {
        const uint32_t start_pos = args->start_pos;
        const uint32_t end_pos = start_pos + T;
        const bool is_tree = (args->tree_mode != 0u);
        if (eng->is_split && T > 8u) return -2;
        const uint32_t gdn_woff = (args->record_hist != 0u || is_tree) ? args->gdn_write_off : 0u;
        const uint32_t gdn_npend = args->gdn_n_pending;
        const bool gdn_defer_w = (args->gdn_defer_write != 0u) && (args->record_hist != 0u) && !is_tree;
        const uint32_t carried = gdn_woff & 15u;
        if (gdn_woff >= 32u || carried + T > 16u || gdn_npend > 16u) return -2;
        if (carried && (!gdn_defer_w || carried != gdn_npend)) return -2;
        uint32_t gdn_pend_u32[4] = {0u, 0u, 0u, 0u};
        for (uint32_t p = 0u; p < gdn_npend; ++p) {
            if (args->gdn_pend_slots[p] >= 32u) return -2;
            if (carried && args->gdn_pend_slots[p] != gdn_woff - carried + p) return -2;
            gdn_pend_u32[p >> 2u] |= ((uint32_t)args->gdn_pend_slots[p] << ((p & 3u) * 8u));
        }
        const bool need_rb = (args->record_hist != 0u) || is_tree || (gdn_npend != 0u);
        uint32_t max_depth = T - 1u;
        if (is_tree) {
            max_depth = 0u;
            for (uint32_t t = 0u; t < T; ++t) {
                const uint32_t d = (args->tree_depths_packed[t >> 3u] >> ((t & 7u) * 4u)) & 15u;
                if (d > max_depth) max_depth = d;
            }
        }
        const uint32_t n_groups = is_tree ? (start_pos / eng->indexer_gs) : (end_pos / eng->indexer_gs);
        if (n_groups > eng->scr.max_groups_cap) {
            const uint32_t new_g = std::max<uint32_t>(n_groups, eng->scr.max_groups_cap * 2u);
            eng->scr.build(new_g, eng->lm_head.m0, eng->lm_head.m1, eng->lm_head.n_mats, eng->lm_head.tail_n_mats);
        }
        id<MTLBuffer> sb = eng->ctx->ensure_scratch(eng->scr.total_bytes);
        if (!sb) return -4;

        id<MTLBuffer> rb_buf = nil;
        if (need_rb) {
            rb_buf = eng->ensure_rb(cache->raw_ring);
            if (!rb_buf) return -5;
        }

        // A tree path, reordered slots or a fresh arena use the original X/AB history.
        bool replay_delta = gdn_npend > 0u && gdn_npend <= eng->delta_count && !is_tree;
        for (uint32_t p = 0; replay_delta && p < gdn_npend; ++p)
            replay_delta = args->gdn_pend_slots[p] == eng->delta_first + p;
        eng->delta_count = 0;
        auto remember_delta = [&]() {
            eng->delta_first = gdn_woff - carried;
            // Recomputing old rows from X/AB does not fill their delta slots.
            eng->delta_count = gdn_defer_w && (!carried || replay_delta) ? carried + T : 0u;
        };

        // Wrap dynamic buffers (O(1) persistent page cache hit -> 0 IOKit calls per token!).
        auto b_cos = eng->ctx->wrap(cache->cos_table, true);
        auto b_sin = eng->ctx->wrap(cache->sin_table, true);
        if (!b_cos.buf || !b_sin.buf) return -6;

        id<MTLBuffer> iob = eng->io_buf;
        uint8_t *io_base = (uint8_t *)[iob contents];
        LamqBufRef b_xemb{sb, 0, 0};
        if (args->use_x_emb) {
            if (args->x_emb_cpu != nullptr) {
                std::memcpy(io_base + eng->io_x_off, args->x_emb_cpu, (size_t)T * 2048u * 2u);
                b_xemb = {iob, (NSUInteger)eng->io_x_off, (NSUInteger)(T * 2048u * 2u)};
            } else {
                b_xemb = eng->ctx->wrap_fresh(args->x_emb);
            }
        }
        const bool async_ple_2cb = (!eng->is_split && eng->n_ple > 0u && !eng->layers[0].has_ple && args->ple_fill_cb != nullptr);
        const bool async_ple_split = (eng->is_split && eng->n_ple > 0u && !eng->layers[0].has_ple && args->ple_fill_cb != nullptr);
        LamqBufRef b_ple{sb, 0, 0};
        if (eng->n_ple > 0u) {
            if (async_ple_2cb || async_ple_split) {
                b_ple = {iob, (NSUInteger)eng->io_ple_off, (NSUInteger)(T * 2048u * 2u)};
            } else if (args->ple_emb_cpu != nullptr) {
                std::memcpy(io_base + eng->io_ple_off, args->ple_emb_cpu, (size_t)T * 2048u * 2u);
                b_ple = {iob, (NSUInteger)eng->io_ple_off, (NSUInteger)(T * 2048u * 2u)};
            } else {
                b_ple = eng->ctx->wrap_fresh(args->ple_emb);
            }
        }
        LamqBufRef b_logits{nil, 0, 0};
        if (args->logits_mode != 0u) {
            b_logits = (args->logits_out.ptr != 0u)
                ? eng->ctx->wrap_fresh(args->logits_out)
                : LamqBufRef{iob, (NSUInteger)eng->io_logits_off, (NSUInteger)(T * eng->lm_head.vocab_size * 4u)};
        }
        LamqBufRef b_wide = (args->wide_h_out.ptr != 0u)
            ? eng->ctx->wrap_fresh(args->wide_h_out)
            : ((args->wide_h_out.nbytes != 0u) ? LamqBufRef{iob, (NSUInteger)eng->io_wide_off, (NSUInteger)(T * 8192u * 2u)} : LamqBufRef{nil, 0, 0});
        LamqBufRef b_finh = (args->final_h_out.ptr != 0u)
            ? eng->ctx->wrap_fresh(args->final_h_out)
            : ((args->final_h_out.nbytes != 0u) ? LamqBufRef{iob, (NSUInteger)eng->io_final_off, (NSUInteger)(T * 2048u * 2u)} : LamqBufRef{nil, 0, 0});
        LamqBufRef b_aux = (args->aux_out.ptr != 0u)
            ? eng->ctx->wrap_fresh(args->aux_out)
            : ((args->aux_out.nbytes != 0u) ? LamqBufRef{iob, (NSUInteger)eng->io_aux_off, (NSUInteger)args->aux_out.nbytes} : LamqBufRef{nil, 0, 0});

        // Pre-wrap cache buffers for every layer (zero heap allocations!).
        auto &c_gdn_conv = eng->c_gdn_conv;
        auto &c_gdn_rec = eng->c_gdn_rec;
        auto &c_gdn_alt = eng->c_gdn_alt;
        auto &c_ple_conv = eng->c_ple_conv;
        auto &c_kc = eng->c_kc;
        auto &c_ks = eng->c_ks;
        auto &c_kb = eng->c_kb;
        auto &c_vc = eng->c_vc;
        auto &c_vs = eng->c_vs;
        auto &c_vb = eng->c_vb;
        auto &c_qraw = eng->c_qraw;
        auto &c_qcmp = eng->c_qcmp;
        for (uint32_t li = 0; li < eng->n_layers; ++li) {
            const auto &bl = eng->layers[li];
            if (bl.has_ple) {
                c_ple_conv[li] = eng->ctx->wrap(cache->ple_conv[li], true);
                if (!c_ple_conv[li].buf) return -7;
            }
            if (!bl.is_full_attn) {
                c_gdn_conv[li] = eng->ctx->wrap(cache->gdn_conv[li], true);
                c_gdn_rec[li] = eng->ctx->wrap(cache->gdn_rec[li], true);
                if (!c_gdn_conv[li].buf || !c_gdn_rec[li].buf) return -8;
                if (args->record_hist != 0u && !is_tree && !gdn_defer_w) {
                    c_gdn_alt[li] = eng->ctx->wrap(cache->gdn_rec_alt[li], true);
                    if (!c_gdn_alt[li].buf) return -9;
                } else {
                    c_gdn_alt[li] = c_gdn_rec[li];
                }
            } else {
                c_kc[li] = eng->ctx->wrap(cache->k_cache[li], true);
                c_vc[li] = eng->ctx->wrap(cache->v_cache[li], true);
                c_qraw[li] = eng->ctx->wrap(cache->qsa_k_raw[li], true);
                c_qcmp[li] = eng->ctx->wrap(cache->qsa_k_cmp[li], true);
                if (!c_kc[li].buf || !c_vc[li].buf || !c_qraw[li].buf || !c_qcmp[li].buf) return -10;
                if (cache->kv_bits != 0u) {
                    c_ks[li] = eng->ctx->wrap(cache->k_scale[li], true);
                    c_kb[li] = eng->ctx->wrap(cache->k_bias[li], true);
                    c_vs[li] = eng->ctx->wrap(cache->v_scale[li], true);
                    c_vb[li] = eng->ctx->wrap(cache->v_bias[li], true);
                    if (!c_ks[li].buf || !c_kb[li].buf || !c_vs[li].buf || !c_vb[li].buf) return -11;
                } else {
                    c_ks[li] = c_kb[li] = c_vs[li] = c_vb[li] = {sb, 0, 0};
                }
            }
        }

        const bool need_final_norm = (args->logits_mode != 0u) || (b_finh.buf != nil) || (args->aux_capture_final != 0u);
        uint32_t aux_total_slots = 0u;
        if (b_aux.buf != nil) {
            uint64_t m = args->aux_capture_mask;
            while (m) { aux_total_slots += (uint32_t)(m & 1ULL); m >>= 1u; }
            if (args->aux_capture_final) aux_total_slots += 1u;
            if (args->aux_out.ptr == 0u && aux_total_slots > 16u) return -13;
        }
        uint32_t aux_cur_slot = 0u;

        double total_gpu_ms = 0.0;
        uint32_t total_cold_misses = 0u;
        uint64_t total_cold_bytes = 0u;
        args->split_cold_misses_out = 0u;
        args->split_cold_bytes_out = 0u;

        // ====================================================================
        // SINGLE-CB METAL 4 DISPATCH (or 2-CB Layer-0/PLE Overlap / 41-CB Split)
        // ====================================================================
        LamqMtl4Pass pass;
        if (async_ple_2cb) {
            if (!pass.begin_aux(eng->ctx, !eng->use_serial)) return -12;
        } else {
            if (!pass.begin(eng->ctx, !eng->use_serial)) return -12;
        }
        Q4ForwardTimer timer;
        if (args->profile && !eng->is_split) {
            timer.begin(pass, eng->forward_heap, args->profile);
            args->profile->replay_delta = replay_delta;
        }
        bool cb1_chained = false;
        auto barrier = [&]() { pass.barrier(); };

        NSUInteger h_cur_off = eng->scr.h_a;
        NSUInteger h_nxt_off = eng->scr.h_b;
        const bool l0_has_ple = eng->layers[0].has_ple != 0;

        // 0. Embed Lookup / Copy + Tile -> h_cur (+ initial h_norm if layer 0 has no PLE)
        {
            Q4Dims cfg{
                T,
                (args->use_x_emb == 0u && eng->has_gpu_embed) ? 1u : 0u,
                (uint32_t)eng->has_gpu_rows,
                l0_has_ple ? 0u : 1u
            };
            pass.set_pso(eng->p_embed_tile);
            pass.set_buf(0, b_xemb);
            pass.set_buf(1, eng->has_gpu_embed ? eng->embed_dense.buf : sb,
                         eng->has_gpu_embed ? eng->embed_dense.offset : 0);
            pass.set_buf(2, eng->embed_rows.buf ? eng->embed_rows.buf : sb,
                         eng->embed_rows.buf ? eng->embed_rows.offset : 0);
            pass.set_bytes(3, args->token_ids, sizeof(args->token_ids));
            pass.set_buf(4, eng->layers[0].attn_hc.hc_norm);
            pass.set_buf(5, sb, h_cur_off);
            pass.set_buf(6, sb, eng->scr.h_norm);
            pass.set_bytes(7, &cfg, sizeof(cfg));
            pass.dispatch_tgs(MTLSizeMake(T * 4u, 1, 1), MTLSizeMake(256, 1, 1));
            barrier();
        }
        timer.mark(pass, "embed");
        bool h_norm_valid = !l0_has_ple;

        // 1..40: Decoder Layers
        for (uint32_t li = 0; li < eng->n_layers; ++li) {
            auto &bl = eng->layers[li];

            // --- Optional PLE (Layer 1) ---
            if (bl.has_ple) {
                eng->encode_linear(pass, bl.ple_key_proj, T, b_ple.buf, b_ple.offset, sb, eng->scr.ple_k);
                eng->encode_linear(pass, bl.ple_val_proj, T, b_ple.buf, b_ple.offset, sb, eng->scr.ple_v);
                barrier();

                const bool rec = need_rb;
                id<MTLBuffer> gvn_buf = rec ? rb_buf : sb;
                NSUInteger gvn_off = rec ? (eng->rb.ple_gvn_hist + (size_t)bl.ple_slot * eng->rb.ple_gvn_stride)
                                         : eng->scr.ple_gvn;
                {
                    Q4Dims cfg{T, 0u, 0u, 0u};
                    pass.set_pso(eng->p_ple_gate);
                    pass.set_buf(0, sb, eng->scr.ple_k);
                    pass.set_buf(1, sb, h_cur_off);
                    pass.set_buf(2, sb, eng->scr.ple_v);
                    pass.set_buf(3, bl.ple_norm_key);
                    pass.set_buf(4, bl.ple_norm_query);
                    pass.set_buf(5, bl.ple_norm_conv);
                    pass.set_buf(6, sb, eng->scr.ple_gv);
                    pass.set_buf(7, gvn_buf, gvn_off);
                    pass.set_bytes(8, &cfg, sizeof(cfg));
                    pass.dispatch_tgs(MTLSizeMake(T * 4u, 1, 1), MTLSizeMake(256, 1, 1));
                    barrier();
                }
                if (is_tree) {
                    int32_t pmeta[17];
                    pmeta[0] = (int32_t)T;
                    for (uint32_t u = 0u; u < 16u; ++u) pmeta[1u + u] = args->tree_parents[u];
                    NSUInteger prev_off = eng->rb.ple_prev_conv + (size_t)bl.ple_slot * eng->rb.ple_conv_stride;
                    pass.set_pso(eng->p_ple_conv_tree);
                    pass.set_buf(0, sb, eng->scr.ple_gv);
                    pass.set_buf(1, gvn_buf, gvn_off);
                    pass.set_buf(2, bl.ple_conv_w);
                    pass.set_buf(3, c_ple_conv[li]);
                    pass.set_buf(4, sb, h_cur_off);
                    pass.set_buf(5, rb_buf, prev_off);
                    pass.set_bytes(6, pmeta, sizeof(pmeta));
                    pass.dispatch_tgs(MTLSizeMake(32, 1, 1), MTLSizeMake(256, 1, 1));
                    barrier();
                } else {
                    Q4Dims cfg{T, rec ? 1u : 0u, 0u, 0u};
                    id<MTLBuffer> prev_buf = rec ? rb_buf : sb;
                    NSUInteger prev_off = rec ? (eng->rb.ple_prev_conv + (size_t)bl.ple_slot * eng->rb.ple_conv_stride) : 0u;
                    pass.set_pso(eng->p_ple_conv);
                    pass.set_buf(0, sb, eng->scr.ple_gv);
                    pass.set_buf(1, gvn_buf, gvn_off);
                    pass.set_buf(2, bl.ple_conv_w);
                    pass.set_buf(3, c_ple_conv[li]);
                    pass.set_buf(4, sb, h_cur_off);
                    pass.set_buf(5, prev_buf, prev_off);
                    pass.set_bytes(6, &cfg, sizeof(cfg));
                    pass.dispatch_tgs(MTLSizeMake(32, 1, 1), MTLSizeMake(256, 1, 1));
                    barrier();
                }
                timer.mark(pass, "ple");
                h_norm_valid = false;
            }

            if (!h_norm_valid) {
                Q4Dims cfg{T, 0u, 0u, 0u};
                pass.set_pso(eng->p_hc_group_norm);
                pass.set_buf(0, sb, h_cur_off);
                pass.set_buf(1, bl.attn_hc.hc_norm);
                pass.set_buf(2, sb, eng->scr.h_norm);
                pass.set_bytes(3, &cfg, sizeof(cfg));
                pass.dispatch_tgs(MTLSizeMake(T * 4u, 1, 1), MTLSizeMake(256, 1, 1));
                barrier();
                h_norm_valid = true;
            }

            // --- Attention HC Mixer -> h_in[T, 2048], hc_inj[T, 4] ---
            eng->encode_hc(pass, bl.attn_hc, T, sb, eng->scr.h_norm, eng->scr.h_in, eng->scr.hc_inj);
            barrier();

            // Optional DFlash2 aux hidden capture (runs concurrently with attention projections!)
            if (b_aux.buf != nil && li < 64u && ((args->aux_capture_mask >> li) & 1ULL)) {
                Q4Dims cfg{T, 2048u, aux_total_slots * 2048u, aux_cur_slot * 2048u};
                pass.set_pso(eng->p_copy_strided);
                pass.set_buf(0, sb, eng->scr.h_in);
                pass.set_buf(1, b_aux);
                pass.set_bytes(2, &cfg, sizeof(cfg));
                pass.dispatch_tgs(MTLSizeMake(8, T, 1), MTLSizeMake(256, 1, 1));
                aux_cur_slot++;
            }

            timer.mark(pass, "attn_hc", true);
            // --- Attention Block: GDN OR QSA ---
            if (!bl.is_full_attn) {
                const bool rec = need_rb;
                id<MTLBuffer> ab_buf = rec ? rb_buf : sb;
                NSUInteger ab_off = rec ? (eng->rb.gdn_ab_hist + (size_t)bl.gdn_slot * eng->rb.gdn_ab_stride) : eng->scr.ab;
                NSUInteger ab_w_off = rec ? (ab_off + (size_t)gdn_woff * 64u * 2u) : eng->scr.ab;
                id<MTLBuffer> xg_buf = rec ? rb_buf : sb;
                NSUInteger xg_off = rec ? (eng->rb.gdn_x_hist + (size_t)bl.gdn_slot * eng->rb.gdn_x_stride) : eng->scr.x_gdn;
                NSUInteger xg_w_off = rec ? (xg_off + (size_t)gdn_woff * 8192u * 4u) : eng->scr.x_gdn;

                // Start the smaller projection first so its last groups overlap the wide matrix.
                eng->encode_bf16_raw(pass, bl.gdn_in_proj_ab, T, 64u, 2048u, sb, eng->scr.h_in, ab_buf, ab_w_off);
                eng->encode_linear(pass, bl.gdn_qkvz, T, sb, eng->scr.h_in, sb, eng->scr.qkvz);
                barrier();

                timer.mark(pass, "gdn_qkvz_ab", true);
                if (is_tree) {
                    int32_t gmeta[50];
                    gmeta[0] = (int32_t)T;
                    gmeta[1] = (int32_t)bl.gdn_qkvz.M;
                    for (uint32_t k = 0u; k < 48u; ++k) gmeta[2u + k] = args->tree_gdn_anc[k];
                    NSUInteger prev_c_off = eng->rb.gdn_prev_conv + (size_t)bl.gdn_slot * eng->rb.gdn_conv_stride;
                    NSUInteger qkv_h_off = eng->rb.gdn_qkv_hist + (size_t)bl.gdn_slot * eng->rb.gdn_qkv_stride;
                    pass.set_pso(eng->p_gdn_pre_tree);
                    pass.set_buf(0, sb, eng->scr.qkvz);
                    pass.set_buf(1, c_gdn_conv[li]);
                    pass.set_buf(2, bl.gdn_conv_w);
                    pass.set_buf(3, xg_buf, xg_w_off);
                    pass.set_buf(4, rb_buf, prev_c_off);
                    pass.set_buf(5, rb_buf, qkv_h_off);
                    pass.set_bytes(6, gmeta, sizeof(gmeta));
                    pass.dispatch_tgs(MTLSizeMake(64, 1, 1), MTLSizeMake(128, 1, 1));
                    barrier();

                    int32_t smeta[39];
                    smeta[0] = (int32_t)T;
                    for (uint32_t u = 0u; u < 16u; ++u) {
                        smeta[1u + u] = args->tree_parents[u];
                        smeta[17u + u] = (int32_t)args->tree_child_counts[u];
                    }
                    smeta[33] = (int32_t)gdn_woff;
                    smeta[34] = (int32_t)gdn_npend;
                    for (uint32_t k = 0u; k < 4u; ++k) smeta[35u + k] = (int32_t)gdn_pend_u32[k];
                    pass.set_pso(eng->p_gdn_step_tree);
                    pass.set_buf(0, xg_buf, xg_off);
                    pass.set_buf(1, ab_buf, ab_off);
                    pass.set_buf(2, bl.gdn_A_exp_neg);
                    pass.set_buf(3, bl.gdn_dt_bias);
                    pass.set_buf(4, c_gdn_rec[li]);
                    pass.set_buf(5, sb, eng->scr.y_gdn);
                    pass.set_bytes(6, smeta, sizeof(smeta));
                    pass.dispatch_tgs(MTLSizeMake(1, 16, 32), MTLSizeMake(32, 8, 1));
                    barrier();
                } else {
                    {
                        Q4Dims cfg{T, bl.gdn_qkvz.M, rec ? 1u : 0u, 0u};
                        id<MTLBuffer> prev_buf = rec ? rb_buf : sb;
                        NSUInteger prev_c_off = rec ? (eng->rb.gdn_prev_conv + (size_t)bl.gdn_slot * eng->rb.gdn_conv_stride) : 0u;
                        NSUInteger qkv_h_off = rec ? (eng->rb.gdn_qkv_hist + (size_t)bl.gdn_slot * eng->rb.gdn_qkv_stride) : 0u;
                        pass.set_pso(eng->p_gdn_pre);
                        pass.set_buf(0, sb, eng->scr.qkvz);
                        pass.set_buf(1, c_gdn_conv[li]);
                        pass.set_buf(2, bl.gdn_conv_w);
                        pass.set_buf(3, xg_buf, xg_w_off);
                        pass.set_buf(4, prev_buf, prev_c_off);
                        pass.set_buf(5, prev_buf, qkv_h_off);
                        pass.set_bytes(6, &cfg, sizeof(cfg));
                        pass.dispatch_tgs(MTLSizeMake(64, 1, 1), MTLSizeMake(128, 1, 1));
                        barrier();
                    }
                    {
                        const uint32_t gdn_flags = ((args->record_hist != 0u && gdn_npend > 0u && !carried) ? 2u : 0u)
                                                 | (gdn_defer_w ? 4u : 0u) | (replay_delta ? 8u : 0u);
                        Q4GdnCfg cfg = q4_make_gdn_cfg(T, gdn_flags, gdn_woff, gdn_npend, args->gdn_pend_slots);
                        pass.set_pso(eng->p_gdn_step);
                        pass.set_buf(0, xg_buf, xg_off);
                        pass.set_buf(1, ab_buf, ab_off);
                        pass.set_buf(2, bl.gdn_A_exp_neg);
                        pass.set_buf(3, bl.gdn_dt_bias);
                        pass.set_buf(4, c_gdn_rec[li]);
                        pass.set_buf(5, sb, eng->scr.y_gdn);
                        pass.set_buf(6, c_gdn_alt[li]);
                        pass.set_bytes(7, &cfg, sizeof(cfg));
                        pass.set_buf(8, rec ? rb_buf : sb, rec ? eng->rb.gdn_updates + (size_t)bl.gdn_slot * eng->rb.gdn_update_stride : 0u);
                        pass.dispatch_tgs(MTLSizeMake(1, 4, 32), MTLSizeMake(32, 8, 1));
                        barrier();
                    }
                }

                {
                    Q4Dims cfg{T, bl.gdn_qkvz.M, 8192u, (uint32_t)bl.gdn_gate_sigmoid};
                    pass.set_pso(eng->p_gdn_post);
                    pass.set_buf(0, sb, eng->scr.y_gdn);
                    pass.set_buf(1, sb, eng->scr.qkvz);
                    pass.set_buf(2, bl.gdn_norm_w);
                    pass.set_buf(3, sb, eng->scr.core);
                    pass.set_bytes(4, &cfg, sizeof(cfg));
                    pass.dispatch_tgs(MTLSizeMake(T * 32u, 1, 1), MTLSizeMake(128, 1, 1));
                    barrier();
                }

                timer.mark(pass, "gdn_core", true);
                eng->encode_linear(pass, bl.gdn_out_proj, T, sb, eng->scr.core, sb, eng->scr.a_out);
                barrier();
            } else {
                const bool rec = need_rb;
                const uint32_t depths_lo = is_tree ? args->tree_depths_packed[0] : 0u;
                const uint32_t depths_hi = is_tree ? args->tree_depths_packed[1] : 0u;
                if (bl.qsa_kv_idx_lin.kind != Q4_LIN_NONE) {
                    eng->encode_linear(pass, bl.qsa_kv_idx_lin, T, sb, eng->scr.h_in, sb, eng->scr.kv_idx);
                } else {
                    eng->encode_bf16_raw(pass, bl.qsa_kv_idx_w, T, 1664u, 2048u, sb, eng->scr.h_in, sb, eng->scr.kv_idx);
                }
                eng->encode_linear(pass, bl.qsa_q_proj, T, sb, eng->scr.h_in, sb, eng->scr.q_raw);
                barrier();

                timer.mark(pass, "qsa_qkv", true);
                {
                    uint32_t q_meta[5] = {T, start_pos, depths_lo, depths_hi, is_tree ? 1u : 0u};
                    pass.set_pso(eng->p_qsa_prep_q);
                    pass.set_buf(0, sb, eng->scr.q_raw);
                    pass.set_buf(1, bl.qsa_q_norm);
                    pass.set_buf(2, b_cos);
                    pass.set_buf(3, b_sin);
                    pass.set_buf(4, sb, eng->scr.q_rot);
                    pass.set_buf(5, sb, eng->scr.gate);
                    pass.set_bytes(6, q_meta, sizeof(q_meta));
                    pass.dispatch_tgs(MTLSizeMake(T * 16u, 1, 1), MTLSizeMake(256, 1, 1));
                }
                {
                    uint32_t kv_meta[7] = {T, start_pos, start_pos, cache->cap, depths_lo, depths_hi, is_tree ? 1u : 0u};
                    pass.set_pso(eng->p_qsa_kv_store[kv_idx_mode]);
                    pass.set_buf(0, sb, eng->scr.kv_idx);
                    pass.set_buf(1, bl.qsa_k_norm);
                    pass.set_buf(2, b_cos);
                    pass.set_buf(3, b_sin);
                    pass.set_buf(4, c_kc[li]);
                    pass.set_buf(5, c_ks[li]);
                    pass.set_buf(6, c_kb[li]);
                    pass.set_buf(7, c_vc[li]);
                    pass.set_buf(8, c_vs[li]);
                    pass.set_buf(9, c_vb[li]);
                    pass.set_bytes(10, kv_meta, sizeof(kv_meta));
                    pass.dispatch_tgs(MTLSizeMake(T * 2u, 1, 1), MTLSizeMake(256, 1, 1));
                }
                {
                    uint32_t iq_meta[5] = {T, start_pos, depths_lo, depths_hi, is_tree ? 1u : 0u};
                    pass.set_pso(eng->p_qsa_prep_iq);
                    pass.set_buf(0, sb, eng->scr.kv_idx);
                    pass.set_buf(1, bl.qsa_idx_q_norm);
                    pass.set_buf(2, b_cos);
                    pass.set_buf(3, b_sin);
                    pass.set_buf(4, sb, eng->scr.iq_rot);
                    pass.set_bytes(5, iq_meta, sizeof(iq_meta));
                    pass.dispatch_tgs(MTLSizeMake(T * 4u, 1, 1), MTLSizeMake(128, 1, 1));
                }
                if (is_tree) {
                    Q4Dims cfg{T, 0u, 0u, 0u};
                    NSUInteger ik_off = eng->rb.qsa_ik_hist + (size_t)bl.qsa_slot * eng->rb.qsa_ik_stride;
                    pass.set_pso(eng->p_qsa_save_ik_tree);
                    pass.set_buf(0, sb, eng->scr.kv_idx);
                    pass.set_buf(1, rb_buf, ik_off);
                    pass.set_bytes(2, &cfg, sizeof(cfg));
                    pass.dispatch_tgs(MTLSizeMake(1, 1, 1), MTLSizeMake(128, 1, 1));
                } else {
                    uint32_t meta[6] = {T, start_pos, cache->raw_ring, rec ? 1u : 0u, 0u, 128u};
                    id<MTLBuffer> prev_buf = rec ? rb_buf : sb;
                    NSUInteger pr_off = rec ? (eng->rb.qsa_prev_ring + (size_t)bl.qsa_slot * eng->rb.qsa_ring_stride) : 0u;
                    NSUInteger ik_off = rec ? (eng->rb.qsa_ik_hist + (size_t)bl.qsa_slot * eng->rb.qsa_ik_stride) : 0u;
                    eng->qsa_keys[bl.qsa_slot].invalidate(start_pos);
                    pass.set_pso(eng->p_qsa_update_ik);
                    pass.set_buf(0, sb, eng->scr.kv_idx);
                    pass.set_buf(1, bl.qsa_idx_k_norm);
                    pass.set_buf(2, b_cos);
                    pass.set_buf(3, b_sin);
                    pass.set_buf(4, c_qraw[li]);
                    pass.set_buf(5, c_qcmp[li]);
                    pass.set_buf(6, prev_buf, pr_off);
                    pass.set_buf(7, prev_buf, ik_off);
                    pass.set_bytes(8, meta, sizeof(meta));
                    pass.dispatch_tgs(MTLSizeMake(1, 1, 1), MTLSizeMake(128, 1, 1));
                }
                barrier();

                const uint32_t max_end = is_tree ? (start_pos + max_depth + 1u) : end_pos;
                timer.mark(pass, "qsa_prep_kv", true);
                const bool is_sparse = (max_end > eng->indexer_budget) && (n_groups > 0u);
                const uint32_t keep = std::min<uint32_t>(eng->indexer_budget / eng->indexer_gs, n_groups);
                if (is_sparse) {
                    eng->encode_qsa_index(pass, sb, c_qcmp[li], {T, start_pos, n_groups, is_tree ? 1u : 0u},
                                          keep, &eng->qsa_keys[bl.qsa_slot]);
                }

                timer.mark(pass, "qsa_index", true);
                id<MTLComputePipelineState> sgm_st = is_sparse
                    ? eng->p_qsa_sparse_sdpa_sgm[kv_idx_mode]
                    : eng->p_qsa_dense_sdpa_sgm[kv_idx_mode];
                const bool use_sgm = (sgm_st != nil);
                const bool use_dense_m = (!use_sgm && !is_sparse && T >= 2u && eng->p_qsa_dense_sdpa_m[kv_idx_mode][0] != nil);
                const uint32_t sdpa_tb = (T <= 4u) ? T : ((T <= 6u) ? 3u : 4u);
                const uint32_t sdpa_ng = use_dense_m ? ((T + sdpa_tb - 1u) / sdpa_tb) : T;
                // Keep enough independent attention tiles for narrow verification batches.
                const uint32_t sdpa_splits = use_sgm
                    ? ((T <= 4u) ? 12u : (T == 5u ? 8u : 6u))
                    : (use_dense_m ? ((sdpa_ng == 1u) ? 16u : 12u) : ((T <= 2u) ? 12u : 8u));
                uint32_t meta[14] = {
                    T, start_pos, cache->cap, sdpa_splits, keep,
                    0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
                    is_tree ? T : 0u
                };
                if (is_tree) {
                    for (uint32_t k = 0u; k < 8u; ++k) meta[5u + k] = args->tree_anc[k];
                }
                id<MTLComputePipelineState> sdpa_st = use_sgm
                    ? sgm_st
                    : (is_sparse
                        ? eng->p_qsa_sparse_sdpa[kv_idx_mode]
                        : (use_dense_m ? eng->p_qsa_dense_sdpa_m[kv_idx_mode][sdpa_tb - 2u]
                                       : eng->p_qsa_dense_sdpa[kv_idx_mode]));
                pass.set_pso(sdpa_st);
                pass.set_buf(0, sb, eng->scr.q_rot);
                pass.set_buf(1, c_kc[li]);
                pass.set_buf(2, c_ks[li]);
                pass.set_buf(3, c_kb[li]);
                pass.set_buf(4, c_vc[li]);
                pass.set_buf(5, c_vs[li]);
                pass.set_buf(6, c_vb[li]);
                pass.set_buf(7, sb, eng->scr.group_ids);
                pass.set_buf(8, sb, eng->scr.o_part);
                pass.set_buf(9, sb, eng->scr.lse_part);
                pass.set_bytes(10, meta, sizeof(meta));
                pass.dispatch_tgs(MTLSizeMake(1, sdpa_ng * 2u, sdpa_splits), MTLSizeMake(use_sgm ? 128u : 256u, 1, 1));
                barrier();

                {
                    Q4Dims cfg{T, sdpa_splits, 0u, 0u};
                    pass.set_pso(eng->p_qsa_merge_gate);
                    pass.set_buf(0, sb, eng->scr.o_part);
                    pass.set_buf(1, sb, eng->scr.lse_part);
                    pass.set_buf(2, sb, eng->scr.gate);
                    pass.set_buf(3, sb, eng->scr.attn_gated);
                    pass.set_bytes(4, &cfg, sizeof(cfg));
                    pass.dispatch_tgs(MTLSizeMake(T * 16u, 1, 1), MTLSizeMake(256, 1, 1));
                    barrier();
                }

                timer.mark(pass, "qsa_sdpa", true);
                eng->encode_linear(pass, bl.qsa_o_proj, T, sb, eng->scr.attn_gated, sb, eng->scr.a_out);
                barrier();
            }

            timer.mark(pass, bl.is_full_attn ? "qsa_out" : "gdn_out", true);
            // --- Post-Attention HC Combine + Fused MLP hc_norm ---
            {
                Q4Dims cfg{T, 1u, 0u, 0u};
                pass.set_pso(eng->p_hc_combine_norm);
                pass.set_buf(0, sb, h_cur_off);
                pass.set_buf(1, sb, eng->scr.a_out);
                pass.set_buf(2, sb, eng->scr.hc_inj);
                pass.set_buf(3, bl.mlp_hc.hc_norm);
                pass.set_buf(4, sb, h_nxt_off);
                pass.set_buf(5, sb, eng->scr.h_norm);
                pass.set_bytes(6, &cfg, sizeof(cfg));
                pass.dispatch_tgs(MTLSizeMake(T * 4u, 1, 1), MTLSizeMake(256, 1, 1));
                barrier();
                std::swap(h_cur_off, h_nxt_off);
            }

            // --- MLP HC Mixer -> h_in[T, 2048], hc_inj[T, 4] ---
            eng->encode_hc(pass, bl.mlp_hc, T, sb, eng->scr.h_norm, eng->scr.h_in, eng->scr.hc_inj);
            barrier();

            timer.mark(pass, timer.out && timer.out->detailed ? "combine_mlp_hc" : "attention_hc");
            // --- 256-Expert MoE + Shared Expert (4-way hardware concurrency!) ---
            eng->encode_linear(pass, bl.sh_gu, T, sb, eng->scr.h_in, sb, eng->scr.sh_gu);
            eng->encode_bf16_raw(pass, bl.sh_gate_w, T, 1u, 2048u, sb, eng->scr.h_in, sb, eng->scr.sh_gate);
            eng->encode_router(pass, bl.router_w, bl.router_w_bf16 != 0, T, sb, eng->scr.h_in, sb, eng->scr.r_logits);
            {
                pass.set_pso(eng->p_rht2048);
                pass.set_buf(0, sb, eng->scr.h_in);
                pass.set_buf(1, bl.gu_s_in);
                pass.set_buf(2, sb, eng->scr.xr_gu);
                pass.dispatch_tgs(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
            }
            barrier();

            timer.mark(pass, "shared_router_rht", true);
            {
                Q4Dims cfg{T, 0u, 0u, 0u};
                pass.set_pso(eng->p_sh_swiglu);
                pass.set_buf(0, sb, eng->scr.sh_gu);
                pass.set_buf(1, sb, eng->scr.sh_mid);
                pass.set_bytes(2, &cfg, sizeof(cfg));
                pass.dispatch_tgs(MTLSizeMake(T * 2u, 1, 1), MTLSizeMake(256, 1, 1));
            }
            if (bl.split.is_split) {
                auto &spl = bl.split;
                // Write routed expert IDs directly into unified-memory io_buf for zero-copy CPU readback!
                {
                    pass.set_pso(eng->p_router_top8);
                    pass.set_buf(0, sb, eng->scr.r_logits);
                    pass.set_buf(1, iob, eng->io_split_eids_off);
                    pass.set_buf(2, sb, eng->scr.r_topw);
                    pass.dispatch_tgs(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
                }
                if (pass.commit_and_wait() != 0) return -20;
                total_gpu_ms += eng->ctx->last_gpu_ms;

                const uint32_t n_slots = T * 8u;
                const uint32_t *eids_ptr = (const uint32_t *)(io_base + eng->io_split_eids_off);
                id<MTLBuffer> meta_buf = eng->split_meta_buf;
                uint8_t *meta_base = (uint8_t *)[meta_buf contents];
                const bool use_pread = (args->split_io_mode != 0u);

                if (!spl.has_dyn_pool) {
                    Q4SplitSlotItem res_items[64];
                    Q4SplitSlotItem cold_items[64];
                    uint32_t n_res = 0u, n_cold_slots = 0u;
                    int16_t cold_local[256];
                    std::memset(cold_local, -1, sizeof(cold_local));
                    uint32_t cold_eids[64];
                    uint32_t n_uniq_cold = 0u;
                    for (uint32_t s = 0u; s < n_slots; ++s) {
                        const uint32_t e = eids_ptr[s] & 255u;
                        const int32_t hid = spl.hot_id_map[e];
                        if (hid >= 0) {
                            res_items[n_res++] = {(uint8_t)s, spl.gu_fid[e], spl.dn_fid[e], (uint16_t)hid};
                        } else {
                            int16_t loc = cold_local[e];
                            if (loc < 0) {
                                loc = (int16_t)(n_uniq_cold++);
                                cold_local[e] = loc;
                                cold_eids[loc] = e;
                            }
                            cold_items[n_cold_slots++] = {(uint8_t)s, spl.gu_fid[e], spl.dn_fid[e], (uint16_t)loc};
                        }
                    }

                    Q4ColdReadReq reqs[64];
                    id<MTLBuffer> cbuf = nil;
                    if (n_uniq_cold > 0u) {
                        size_t tot_b = 0u;
                        for (uint32_t i = 0u; i < n_uniq_cold; ++i) tot_b += spl.cold_nbytes[cold_eids[i]];
                        cbuf = eng->ensure_cold_stage(tot_b);
                        if (!cbuf) return -24;
                        uint8_t *c_base = (uint8_t *)[cbuf contents];
                        uint32_t *c_gc = (uint32_t *)(meta_base + Q4NativeEngine::kSplitColdGuCoffOff);
                        uint32_t *c_gs = (uint32_t *)(meta_base + Q4NativeEngine::kSplitColdGuSoffOff);
                        uint32_t *c_dc = (uint32_t *)(meta_base + Q4NativeEngine::kSplitColdDnCoffOff);
                        uint32_t *c_ds = (uint32_t *)(meta_base + Q4NativeEngine::kSplitColdDnSoffOff);
                        uint32_t *c_sg = (uint32_t *)(meta_base + Q4NativeEngine::kSplitColdSignOff);
                        size_t pos = 0u;
                        for (uint32_t i = 0u; i < n_uniq_cold; ++i) {
                            const uint32_t e = cold_eids[i];
                            const uint32_t nb = spl.cold_nbytes[e];
                            const uint32_t *lay = spl.cold_layout + (size_t)e * 5u;
                            c_gc[i] = (uint32_t)((pos + lay[0]) >> 2u);
                            c_gs[i] = (uint32_t)((pos + lay[1]) >> 1u);
                            c_dc[i] = (uint32_t)((pos + lay[2]) >> 2u);
                            c_ds[i] = (uint32_t)((pos + lay[3]) >> 1u);
                            c_sg[i] = (uint32_t)((pos + lay[4]) >> 2u);
                            const bool use_mm = (!use_pread && spl.cold_mm_base != nullptr &&
                                                 spl.cold_file_off[e] + nb <= spl.cold_mm_len);
                            reqs[i] = {
                                spl.select_fd(e, use_pread),
                                use_mm ? (spl.cold_mm_base + spl.cold_file_off[e]) : nullptr,
                                spl.cold_file_off[e],
                                c_base + pos,
                                nb
                            };
                            pos += nb;
                        }
                        total_cold_misses += n_uniq_cold;
                        total_cold_bytes += tot_b;
                    }

                    LamqBufRef c_ref{cbuf, 0, (NSUInteger)eng->cold_stage_cap};
                    LamqBufRef c_gc_ref{meta_buf, Q4NativeEngine::kSplitColdGuCoffOff, 1024u};
                    LamqBufRef c_gs_ref{meta_buf, Q4NativeEngine::kSplitColdGuSoffOff, 1024u};
                    LamqBufRef c_dc_ref{meta_buf, Q4NativeEngine::kSplitColdDnCoffOff, 1024u};
                    LamqBufRef c_ds_ref{meta_buf, Q4NativeEngine::kSplitColdDnSoffOff, 1024u};
                    LamqBufRef c_sg_ref{meta_buf, Q4NativeEngine::kSplitColdSignOff, 1024u};

                    const bool do_overlap_hot = (T > 1u && n_res >= 8u && n_uniq_cold > 0u) && (
                        eng->split_overlap_mode == 1 ||
                        (eng->split_overlap_mode < 0 && eng->split_read_ema_ms > 0.50)
                    );
                    if (do_overlap_hot) {
                        // Overlap CB_hot (sh_dn + resident experts) with parallel CPU cold reads!
                        Q4SplitPlanCounts cnt_a = q4_build_f456_plan_cpu(
                            res_items, n_res, meta_base,
                            Q4NativeEngine::kSplitPlanAOff, Q4NativeEngine::kSplitSubSlotsAOff, Q4NativeEngine::kSplitSubEidsAOff
                        );
                        if (!pass.begin(eng->ctx, !eng->use_serial)) return -12;
                        eng->encode_linear(pass, bl.sh_dn, T, sb, eng->scr.sh_mid, sb, eng->scr.sh_dn);
                        eng->encode_split_moe_pass(
                            pass, sb, meta_buf,
                            Q4NativeEngine::kSplitPlanAOff, Q4NativeEngine::kSplitSubSlotsAOff, Q4NativeEngine::kSplitSubEidsAOff,
                            cnt_a,
                            spl.hot_gu_codes, spl.hot_gu_scales, spl.hot_gu_coff, spl.hot_gu_soff, spl.gu_luts,
                            spl.hot_dn_codes, spl.hot_dn_scales, spl.hot_dn_coff, spl.hot_dn_soff, spl.dn_luts,
                            spl.hot_sign_bits, spl.hot_sign_offs
                        );
                        if (pass.commit_async() != 0) return -20;

                        const auto rd_t0 = std::chrono::steady_clock::now();
                        const bool read_ok = q4_read_cold_parallel(reqs, n_uniq_cold);
                        const double rd_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - rd_t0).count();
                        eng->split_read_ema_ms = (eng->split_read_ema_ms <= 0.0) ? rd_ms : (0.7 * eng->split_read_ema_ms + 0.3 * rd_ms);
                        Q4SplitPlanCounts cnt_b = q4_build_f456_plan_cpu(
                            cold_items, n_cold_slots, meta_base,
                            Q4NativeEngine::kSplitPlanBOff, Q4NativeEngine::kSplitSubSlotsBOff, Q4NativeEngine::kSplitSubEidsBOff
                        );
                        if (pass.wait() != 0) return -20;
                        total_gpu_ms += eng->ctx->last_gpu_ms;
                        if (!read_ok) return -25;

                        if (!pass.begin(eng->ctx, !eng->use_serial)) return -12;
                        eng->encode_split_moe_pass(
                            pass, sb, meta_buf,
                            Q4NativeEngine::kSplitPlanBOff, Q4NativeEngine::kSplitSubSlotsBOff, Q4NativeEngine::kSplitSubEidsBOff,
                            cnt_b,
                            c_ref, c_ref, c_gc_ref, c_gs_ref, spl.gu_luts,
                            c_ref, c_ref, c_dc_ref, c_ds_ref, spl.dn_luts,
                            c_ref, c_sg_ref
                        );
                        barrier();
                    } else if (n_res > 0u && n_uniq_cold > 0u) {
                        // Warm fast-path: read cold in ~40 us and merge BOTH hot + cold + next layer into ONE CB!
                        const auto rd_t0 = std::chrono::steady_clock::now();
                        if (!q4_read_cold_parallel(reqs, n_uniq_cold)) return -25;
                        const double rd_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - rd_t0).count();
                        eng->split_read_ema_ms = (eng->split_read_ema_ms <= 0.0) ? rd_ms : (0.7 * eng->split_read_ema_ms + 0.3 * rd_ms);
                        Q4SplitPlanCounts cnt_a = q4_build_f456_plan_cpu(
                            res_items, n_res, meta_base,
                            Q4NativeEngine::kSplitPlanAOff, Q4NativeEngine::kSplitSubSlotsAOff, Q4NativeEngine::kSplitSubEidsAOff
                        );
                        Q4SplitPlanCounts cnt_b = q4_build_f456_plan_cpu(
                            cold_items, n_cold_slots, meta_base,
                            Q4NativeEngine::kSplitPlanBOff, Q4NativeEngine::kSplitSubSlotsBOff, Q4NativeEngine::kSplitSubEidsBOff
                        );
                        if (!pass.begin(eng->ctx, !eng->use_serial)) return -12;
                        eng->encode_linear(pass, bl.sh_dn, T, sb, eng->scr.sh_mid, sb, eng->scr.sh_dn);
                        eng->encode_split_moe_pass(
                            pass, sb, meta_buf,
                            Q4NativeEngine::kSplitPlanAOff, Q4NativeEngine::kSplitSubSlotsAOff, Q4NativeEngine::kSplitSubEidsAOff,
                            cnt_a,
                            spl.hot_gu_codes, spl.hot_gu_scales, spl.hot_gu_coff, spl.hot_gu_soff, spl.gu_luts,
                            spl.hot_dn_codes, spl.hot_dn_scales, spl.hot_dn_coff, spl.hot_dn_soff, spl.dn_luts,
                            spl.hot_sign_bits, spl.hot_sign_offs
                        );
                        barrier();
                        eng->encode_split_moe_pass(
                            pass, sb, meta_buf,
                            Q4NativeEngine::kSplitPlanBOff, Q4NativeEngine::kSplitSubSlotsBOff, Q4NativeEngine::kSplitSubEidsBOff,
                            cnt_b,
                            c_ref, c_ref, c_gc_ref, c_gs_ref, spl.gu_luts,
                            c_ref, c_ref, c_dc_ref, c_ds_ref, spl.dn_luts,
                            c_ref, c_sg_ref
                        );
                        barrier();
                    } else if (n_uniq_cold > 0u) {
                        const auto rd_t0 = std::chrono::steady_clock::now();
                        if (!q4_read_cold_parallel(reqs, n_uniq_cold)) return -25;
                        const double rd_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - rd_t0).count();
                        eng->split_read_ema_ms = (eng->split_read_ema_ms <= 0.0) ? rd_ms : (0.7 * eng->split_read_ema_ms + 0.3 * rd_ms);
                        Q4SplitPlanCounts cnt_b = q4_build_f456_plan_cpu(
                            cold_items, n_cold_slots, meta_base,
                            Q4NativeEngine::kSplitPlanBOff, Q4NativeEngine::kSplitSubSlotsBOff, Q4NativeEngine::kSplitSubEidsBOff
                        );
                        if (!pass.begin(eng->ctx, !eng->use_serial)) return -12;
                        eng->encode_linear(pass, bl.sh_dn, T, sb, eng->scr.sh_mid, sb, eng->scr.sh_dn);
                        eng->encode_split_moe_pass(
                            pass, sb, meta_buf,
                            Q4NativeEngine::kSplitPlanBOff, Q4NativeEngine::kSplitSubSlotsBOff, Q4NativeEngine::kSplitSubEidsBOff,
                            cnt_b,
                            c_ref, c_ref, c_gc_ref, c_gs_ref, spl.gu_luts,
                            c_ref, c_ref, c_dc_ref, c_ds_ref, spl.dn_luts,
                            c_ref, c_sg_ref
                        );
                        barrier();
                    } else {
                        Q4SplitPlanCounts cnt_a = q4_build_f456_plan_cpu(
                            res_items, n_res, meta_base,
                            Q4NativeEngine::kSplitPlanAOff, Q4NativeEngine::kSplitSubSlotsAOff, Q4NativeEngine::kSplitSubEidsAOff
                        );
                        if (!pass.begin(eng->ctx, !eng->use_serial)) return -12;
                        eng->encode_linear(pass, bl.sh_dn, T, sb, eng->scr.sh_mid, sb, eng->scr.sh_dn);
                        eng->encode_split_moe_pass(
                            pass, sb, meta_buf,
                            Q4NativeEngine::kSplitPlanAOff, Q4NativeEngine::kSplitSubSlotsAOff, Q4NativeEngine::kSplitSubEidsAOff,
                            cnt_a,
                            spl.hot_gu_codes, spl.hot_gu_scales, spl.hot_gu_coff, spl.hot_gu_soff, spl.gu_luts,
                            spl.hot_dn_codes, spl.hot_dn_scales, spl.hot_dn_coff, spl.hot_dn_soff, spl.dn_luts,
                            spl.hot_sign_bits, spl.hot_sign_offs
                        );
                        barrier();
                    }
                } else {
                    // Unified dynamic GPU pool (`_DynamicExpertPool` LRU in C++!)
                    uint8_t pinned[256] = {0};
                    uint8_t miss_seen[256] = {0};
                    uint32_t miss_eids[64];
                    uint32_t n_miss_u = 0u;
                    for (uint32_t s = 0u; s < n_slots; ++s) {
                        const uint32_t e = eids_ptr[s] & 255u;
                        const int32_t rs = spl.resident_slot[e];
                        if (rs >= 0) {
                            if (!pinned[rs]) {
                                spl.tick++;
                                spl.slot_ticks[(size_t)rs] = spl.tick;
                                pinned[rs] = 1u;
                                spl.hits++;
                            }
                        } else if (rs == -1 && !miss_seen[e]) {
                            miss_seen[e] = 1u;
                            miss_eids[n_miss_u++] = e;
                        }
                    }
                    if (n_miss_u > 1u) {
                        std::sort(miss_eids, miss_eids + n_miss_u, [&](uint32_t a, uint32_t b) {
                            return spl.cold_nbytes[a] > spl.cold_nbytes[b];
                        });
                    }
                    struct LoadPair { uint32_t eid; int32_t slot; size_t stage_off; uint32_t nbytes; };
                    LoadPair to_load[64];
                    uint32_t n_to_load = 0u;
                    uint8_t is_prom[256] = {0};
                    int16_t ovf_local[256];
                    std::memset(ovf_local, -1, sizeof(ovf_local));
                    uint32_t ovf_eids[64];
                    uint32_t n_ovf_u = 0u;
                    size_t prom_tot_bytes = 0u;
                    for (uint32_t i = 0u; i < n_miss_u; ++i) {
                        const uint32_t e = miss_eids[i];
                        spl.misses++;
                        const int32_t b0 = spl.min_bucket[e];
                        const int32_t sl = (b0 >= 0) ? spl.acquire_slot(b0, pinned) : -1;
                        if (sl >= 0) {
                            const int32_t old_e = spl.slot_experts[(size_t)sl];
                            if (old_e >= 0) {
                                spl.resident_slot[old_e] = -1;
                                spl.evictions++;
                            } else {
                                spl.resident_count++;
                            }
                            spl.slot_experts[(size_t)sl] = (int32_t)e;
                            spl.resident_slot[e] = sl;
                            spl.tick++;
                            spl.slot_ticks[(size_t)sl] = spl.tick;
                            pinned[sl] = 1u;
                            is_prom[e] = 1u;
                            const uint32_t nb = spl.cold_nbytes[e];
                            to_load[n_to_load++] = {e, sl, prom_tot_bytes, nb};
                            prom_tot_bytes += nb;
                        } else {
                            ovf_local[e] = (int16_t)(n_ovf_u);
                            ovf_eids[n_ovf_u++] = e;
                        }
                    }

                    Q4SplitSlotItem hit_items[64], prom_items[64], ovf_items[64];
                    uint32_t n_hit = 0u, n_prom = 0u, n_ovf = 0u;
                    for (uint32_t s = 0u; s < n_slots; ++s) {
                        const uint32_t e = eids_ptr[s] & 255u;
                        if (is_prom[e]) {
                            prom_items[n_prom++] = {(uint8_t)s, spl.gu_fid[e], spl.dn_fid[e], (uint16_t)e};
                        } else if (ovf_local[e] >= 0) {
                            ovf_items[n_ovf++] = {(uint8_t)s, spl.gu_fid[e], spl.dn_fid[e], (uint16_t)ovf_local[e]};
                        } else {
                            hit_items[n_hit++] = {(uint8_t)s, spl.gu_fid[e], spl.dn_fid[e], (uint16_t)e};
                        }
                    }

                    const bool overlap_hit = (T > 1u && n_hit >= 8u && (n_to_load > 0u || n_ovf_u > 0u)) && (
                        eng->split_overlap_mode == 1 ||
                        (eng->split_overlap_mode < 0 && eng->split_read_ema_ms > 0.50)
                    );
                    Q4ColdReadReq reqs[64];
                    uint32_t n_reqs = 0u;
                    id<MTLBuffer> cbuf = nil;
                    if (n_to_load > 0u) {
                        if (overlap_hit) {
                            if (eng->cold_cpu_stage.size() < prom_tot_bytes) eng->cold_cpu_stage.resize(prom_tot_bytes);
                        }
                        for (uint32_t i = 0u; i < n_to_load; ++i) {
                            const uint32_t e = to_load[i].eid;
                            const uint32_t nb = to_load[i].nbytes;
                            uint8_t *dst_p = overlap_hit
                                ? (eng->cold_cpu_stage.data() + to_load[i].stage_off)
                                : (spl.pool_u8 + spl.slot_byte_off[(size_t)to_load[i].slot]);
                            const bool use_mm = (!use_pread && spl.cold_mm_base != nullptr &&
                                                 spl.cold_file_off[e] + nb <= spl.cold_mm_len);
                            reqs[n_reqs++] = {
                                spl.select_fd(e, use_pread),
                                use_mm ? (spl.cold_mm_base + spl.cold_file_off[e]) : nullptr,
                                spl.cold_file_off[e],
                                dst_p,
                                nb
                            };
                        }
                        total_cold_misses += n_to_load;
                        total_cold_bytes += prom_tot_bytes;
                    }
                    if (n_ovf_u > 0u) {
                        size_t ovf_tot = 0u;
                        for (uint32_t i = 0u; i < n_ovf_u; ++i) ovf_tot += spl.cold_nbytes[ovf_eids[i]];
                        cbuf = eng->ensure_cold_stage(ovf_tot);
                        if (!cbuf) return -24;
                        uint8_t *c_base = (uint8_t *)[cbuf contents];
                        uint32_t *c_gc = (uint32_t *)(meta_base + Q4NativeEngine::kSplitColdGuCoffOff);
                        uint32_t *c_gs = (uint32_t *)(meta_base + Q4NativeEngine::kSplitColdGuSoffOff);
                        uint32_t *c_dc = (uint32_t *)(meta_base + Q4NativeEngine::kSplitColdDnCoffOff);
                        uint32_t *c_ds = (uint32_t *)(meta_base + Q4NativeEngine::kSplitColdDnSoffOff);
                        uint32_t *c_sg = (uint32_t *)(meta_base + Q4NativeEngine::kSplitColdSignOff);
                        size_t pos = 0u;
                        for (uint32_t i = 0u; i < n_ovf_u; ++i) {
                            const uint32_t e = ovf_eids[i];
                            const uint32_t nb = spl.cold_nbytes[e];
                            const uint32_t *lay = spl.cold_layout + (size_t)e * 5u;
                            c_gc[i] = (uint32_t)((pos + lay[0]) >> 2u);
                            c_gs[i] = (uint32_t)((pos + lay[1]) >> 1u);
                            c_dc[i] = (uint32_t)((pos + lay[2]) >> 2u);
                            c_ds[i] = (uint32_t)((pos + lay[3]) >> 1u);
                            c_sg[i] = (uint32_t)((pos + lay[4]) >> 2u);
                            const bool use_mm = (!use_pread && spl.cold_mm_base != nullptr &&
                                                 spl.cold_file_off[e] + nb <= spl.cold_mm_len);
                            reqs[n_reqs++] = {
                                spl.select_fd(e, use_pread),
                                use_mm ? (spl.cold_mm_base + spl.cold_file_off[e]) : nullptr,
                                spl.cold_file_off[e],
                                c_base + pos,
                                nb
                            };
                            pos += nb;
                        }
                        total_cold_misses += n_ovf_u;
                        total_cold_bytes += ovf_tot;
                    }

                    LamqBufRef c_ref{cbuf, 0, (NSUInteger)eng->cold_stage_cap};
                    LamqBufRef c_gc_ref{meta_buf, Q4NativeEngine::kSplitColdGuCoffOff, 1024u};
                    LamqBufRef c_gs_ref{meta_buf, Q4NativeEngine::kSplitColdGuSoffOff, 1024u};
                    LamqBufRef c_dc_ref{meta_buf, Q4NativeEngine::kSplitColdDnCoffOff, 1024u};
                    LamqBufRef c_ds_ref{meta_buf, Q4NativeEngine::kSplitColdDnSoffOff, 1024u};
                    LamqBufRef c_sg_ref{meta_buf, Q4NativeEngine::kSplitColdSignOff, 1024u};

                    if (overlap_hit) {
                        Q4SplitPlanCounts cnt_a = q4_build_f456_plan_cpu(
                            hit_items, n_hit, meta_base,
                            Q4NativeEngine::kSplitPlanAOff, Q4NativeEngine::kSplitSubSlotsAOff, Q4NativeEngine::kSplitSubEidsAOff
                        );
                        if (!pass.begin(eng->ctx, !eng->use_serial)) return -12;
                        eng->encode_linear(pass, bl.sh_dn, T, sb, eng->scr.sh_mid, sb, eng->scr.sh_dn);
                        eng->encode_split_moe_pass(
                            pass, sb, meta_buf,
                            Q4NativeEngine::kSplitPlanAOff, Q4NativeEngine::kSplitSubSlotsAOff, Q4NativeEngine::kSplitSubEidsAOff,
                            cnt_a,
                            spl.pool_words, spl.pool_words, spl.pool_gu_coff, spl.pool_gu_soff, spl.gu_luts,
                            spl.pool_words, spl.pool_words, spl.pool_dn_coff, spl.pool_dn_soff, spl.dn_luts,
                            spl.pool_words, spl.pool_sign_off
                        );
                        if (pass.commit_async() != 0) return -20;

                        const auto rd_t0 = std::chrono::steady_clock::now();
                        const bool read_ok = q4_read_cold_parallel(reqs, n_reqs);
                        const double rd_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - rd_t0).count();
                        eng->split_read_ema_ms = (eng->split_read_ema_ms <= 0.0) ? rd_ms : (0.7 * eng->split_read_ema_ms + 0.3 * rd_ms);
                        Q4SplitPlanCounts cnt_b = q4_build_f456_plan_cpu(
                            prom_items, n_prom, meta_base,
                            Q4NativeEngine::kSplitPlanBOff, Q4NativeEngine::kSplitSubSlotsBOff, Q4NativeEngine::kSplitSubEidsBOff
                        );
                        Q4SplitPlanCounts cnt_c = q4_build_f456_plan_cpu(
                            ovf_items, n_ovf, meta_base,
                            Q4NativeEngine::kSplitPlanCOff, Q4NativeEngine::kSplitSubSlotsCOff, Q4NativeEngine::kSplitSubEidsCOff
                        );
                        if (pass.wait() != 0) return -20;
                        total_gpu_ms += eng->ctx->last_gpu_ms;
                        if (!read_ok) return -25;

                        for (uint32_t i = 0u; i < n_to_load; ++i) {
                            std::memcpy(
                                spl.pool_u8 + spl.slot_byte_off[(size_t)to_load[i].slot],
                                eng->cold_cpu_stage.data() + to_load[i].stage_off,
                                to_load[i].nbytes
                            );
                            spl.patch_slot_offset(to_load[i].eid, to_load[i].slot);
                        }

                        if (!pass.begin(eng->ctx, !eng->use_serial)) return -12;
                        if (n_prom > 0u) {
                            eng->encode_split_moe_pass(
                                pass, sb, meta_buf,
                                Q4NativeEngine::kSplitPlanBOff, Q4NativeEngine::kSplitSubSlotsBOff, Q4NativeEngine::kSplitSubEidsBOff,
                                cnt_b,
                                spl.pool_words, spl.pool_words, spl.pool_gu_coff, spl.pool_gu_soff, spl.gu_luts,
                                spl.pool_words, spl.pool_words, spl.pool_dn_coff, spl.pool_dn_soff, spl.dn_luts,
                                spl.pool_words, spl.pool_sign_off
                            );
                            if (n_ovf > 0u) barrier();
                        }
                        if (n_ovf > 0u) {
                            eng->encode_split_moe_pass(
                                pass, sb, meta_buf,
                                Q4NativeEngine::kSplitPlanCOff, Q4NativeEngine::kSplitSubSlotsCOff, Q4NativeEngine::kSplitSubEidsCOff,
                                cnt_c,
                                c_ref, c_ref, c_gc_ref, c_gs_ref, spl.gu_luts,
                                c_ref, c_ref, c_dc_ref, c_ds_ref, spl.dn_luts,
                                c_ref, c_sg_ref
                            );
                        }
                        barrier();
                    } else if (n_reqs > 0u) {
                        // Direct load into pool_words (zero cold_cpu_stage copy!) + merge ALL hit & prom into ONE Pass A!!
                        const auto rd_t0 = std::chrono::steady_clock::now();
                        if (!q4_read_cold_parallel(reqs, n_reqs)) return -25;
                        const double rd_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - rd_t0).count();
                        eng->split_read_ema_ms = (eng->split_read_ema_ms <= 0.0) ? rd_ms : (0.7 * eng->split_read_ema_ms + 0.3 * rd_ms);
                        for (uint32_t i = 0u; i < n_to_load; ++i) {
                            spl.patch_slot_offset(to_load[i].eid, to_load[i].slot);
                        }
                        // Merge hit_items + prom_items into ONE unified pool pass (shared formats run together!)
                        for (uint32_t i = 0u; i < n_prom; ++i) hit_items[n_hit++] = prom_items[i];
                        Q4SplitPlanCounts cnt_a = q4_build_f456_plan_cpu(
                            hit_items, n_hit, meta_base,
                            Q4NativeEngine::kSplitPlanAOff, Q4NativeEngine::kSplitSubSlotsAOff, Q4NativeEngine::kSplitSubEidsAOff
                        );
                        Q4SplitPlanCounts cnt_c = q4_build_f456_plan_cpu(
                            ovf_items, n_ovf, meta_base,
                            Q4NativeEngine::kSplitPlanCOff, Q4NativeEngine::kSplitSubSlotsCOff, Q4NativeEngine::kSplitSubEidsCOff
                        );
                        if (!pass.begin(eng->ctx, !eng->use_serial)) return -12;
                        eng->encode_linear(pass, bl.sh_dn, T, sb, eng->scr.sh_mid, sb, eng->scr.sh_dn);
                        if (n_hit > 0u) {
                            eng->encode_split_moe_pass(
                                pass, sb, meta_buf,
                                Q4NativeEngine::kSplitPlanAOff, Q4NativeEngine::kSplitSubSlotsAOff, Q4NativeEngine::kSplitSubEidsAOff,
                                cnt_a,
                                spl.pool_words, spl.pool_words, spl.pool_gu_coff, spl.pool_gu_soff, spl.gu_luts,
                                spl.pool_words, spl.pool_words, spl.pool_dn_coff, spl.pool_dn_soff, spl.dn_luts,
                                spl.pool_words, spl.pool_sign_off
                            );
                            if (n_ovf > 0u) barrier();
                        }
                        if (n_ovf > 0u) {
                            eng->encode_split_moe_pass(
                                pass, sb, meta_buf,
                                Q4NativeEngine::kSplitPlanCOff, Q4NativeEngine::kSplitSubSlotsCOff, Q4NativeEngine::kSplitSubEidsCOff,
                                cnt_c,
                                c_ref, c_ref, c_gc_ref, c_gs_ref, spl.gu_luts,
                                c_ref, c_ref, c_dc_ref, c_ds_ref, spl.dn_luts,
                                c_ref, c_sg_ref
                            );
                        }
                        barrier();
                    } else {
                        // 100% resident pool hit -> ZERO I/O, ONE CB!
                        Q4SplitPlanCounts cnt_a = q4_build_f456_plan_cpu(
                            hit_items, n_hit, meta_base,
                            Q4NativeEngine::kSplitPlanAOff, Q4NativeEngine::kSplitSubSlotsAOff, Q4NativeEngine::kSplitSubEidsAOff
                        );
                        if (!pass.begin(eng->ctx, !eng->use_serial)) return -12;
                        eng->encode_linear(pass, bl.sh_dn, T, sb, eng->scr.sh_mid, sb, eng->scr.sh_dn);
                        eng->encode_split_moe_pass(
                            pass, sb, meta_buf,
                            Q4NativeEngine::kSplitPlanAOff, Q4NativeEngine::kSplitSubSlotsAOff, Q4NativeEngine::kSplitSubEidsAOff,
                            cnt_a,
                            spl.pool_words, spl.pool_words, spl.pool_gu_coff, spl.pool_gu_soff, spl.gu_luts,
                            spl.pool_words, spl.pool_words, spl.pool_dn_coff, spl.pool_dn_soff, spl.dn_luts,
                            spl.pool_words, spl.pool_sign_off
                        );
                        barrier();
                    }
                }
            } else {
                const bool both_f456 = (bl.gu_side.f456_mask != 0u && bl.dn_side.f456_mask != 0u);
                if (both_f456) {
                    uint32_t stats_off = 0u;
                    if (timer.out && timer.out->routed_layers < 64u)
                        stats_off = 48u + 12u * 512u + 12u * timer.out->routed_layers++;
                    Q4Dims pcfg{T, bl.gu_side.f456_mask, bl.dn_side.f456_mask, stats_off};
                    pass.set_pso(eng->p_router_top8_plan_f456);
                    pass.set_buf(0, sb, eng->scr.r_logits);
                    pass.set_buf(1, bl.gu_side.exp_fid);
                    pass.set_buf(2, bl.dn_side.exp_fid);
                    pass.set_buf(3, sb, eng->scr.r_eids);
                    pass.set_buf(4, sb, eng->scr.r_topw);
                    pass.set_buf(5, sb, eng->scr.moe_f456_plan);
                    pass.set_bytes(6, &pcfg, sizeof(pcfg));
                    const bool direct_r3 = pcfg.a == 1u && pcfg.b == 2u && pcfg.c == 2u;
                    pass.dispatch_tgs(MTLSizeMake(1, 1, 1), MTLSizeMake(direct_r3 ? 32u : 256u, 1, 1));
                    barrier();

                    timer.mark(pass, "router_plan", true);
                    eng->encode_linear(pass, bl.sh_dn, T, sb, eng->scr.sh_mid, sb, eng->scr.sh_dn);
                    eng->encode_moe_f456(pass, bl.gu_side, T, true, sb, eng->scr.xr_gu, eng->scr.gu_out);
                    barrier();
                } else {
                    {
                        pass.set_pso(eng->p_router_top8);
                        pass.set_buf(0, sb, eng->scr.r_logits);
                        pass.set_buf(1, sb, eng->scr.r_eids);
                        pass.set_buf(2, sb, eng->scr.r_topw);
                        pass.dispatch_tgs(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
                    }
                    barrier();

                    eng->encode_linear(pass, bl.sh_dn, T, sb, eng->scr.sh_mid, sb, eng->scr.sh_dn);
                    const bool any_f456 = (bl.gu_side.f456_mask != 0u || bl.dn_side.f456_mask != 0u);
                    const bool need_legacy_plan = (T > 1u);
                    if (any_f456) {
                        Q4Dims pcfg{T * 8u, bl.gu_side.f456_mask, bl.dn_side.f456_mask, 0u};
                        pass.set_pso(eng->p_moe_plan_f456);
                        pass.set_buf(0, sb, eng->scr.r_eids);
                        pass.set_buf(1, bl.gu_side.exp_fid);
                        pass.set_buf(2, bl.dn_side.exp_fid);
                        pass.set_buf(3, sb, eng->scr.moe_f456_plan);
                        pass.set_bytes(4, &pcfg, sizeof(pcfg));
                        pass.dispatch_tgs(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
                    }
                    const uint32_t leg_plan_cap = (bl.gu_side.pso_plan != nil) ? bl.gu_side.plan_cap : bl.dn_side.plan_cap;
                    if (need_legacy_plan) {
                        const auto &leg_side = (bl.gu_side.pso_plan != nil) ? bl.gu_side : bl.dn_side;
                        uint32_t pmeta[1] = {T * 8u};
                        pass.set_pso(leg_side.pso_plan);
                        pass.set_buf(0, sb, eng->scr.r_eids);
                        pass.set_buf(1, leg_side.exp_fid);
                        pass.set_bytes(2, pmeta, sizeof(pmeta));
                        pass.set_buf(3, sb, eng->scr.moe_plan);
                        pass.dispatch_tgs(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
                    }
                    if (any_f456 || need_legacy_plan) barrier();

                    if (bl.gu_side.f456_mask != 0u) {
                        eng->encode_moe_f456(pass, bl.gu_side, T, true, sb, eng->scr.xr_gu, eng->scr.gu_out);
                    } else {
                        eng->encode_moe_side(
                            pass, bl.gu_side, T, 8u, sb, eng->scr.xr_gu,
                            (T == 1u) ? eng->scr.r_eids : eng->scr.moe_plan, eng->scr.gu_out,
                            leg_plan_cap
                        );
                    }
                    barrier();
                }

                timer.mark(pass, "moe_gu_shared_dn", true);
                // SwiGLU + RHT-512
                {
                    pass.set_pso(eng->p_swiglu_rht512);
                    pass.set_buf(0, sb, eng->scr.gu_out);
                    pass.set_buf(1, bl.dn_s_in_all);
                    pass.set_buf(2, sb, eng->scr.r_eids);
                    pass.set_buf(3, sb, eng->scr.xr_dn);
                    pass.dispatch_tgs(MTLSizeMake(T * 8u, 1, 1), MTLSizeMake(256, 1, 1));
                    barrier();
                }

                timer.mark(pass, "swiglu_rht", true);
                // Routed MoE DN
                if (bl.dn_side.f456_mask != 0u) {
                    eng->encode_moe_f456(pass, bl.dn_side, T, false, sb, eng->scr.xr_dn, eng->scr.dn_out);
                } else {
                    const uint32_t leg_plan_cap_dn = (bl.gu_side.pso_plan != nil) ? bl.gu_side.plan_cap : bl.dn_side.plan_cap;
                    eng->encode_moe_side(
                        pass, bl.dn_side, T, 1u, sb, eng->scr.xr_dn,
                        (T == 1u) ? eng->scr.r_eids : eng->scr.moe_plan, eng->scr.dn_out,
                        leg_plan_cap_dn
                    );
                }
                barrier();
            }

            timer.mark(pass, "moe_dn", true);
            // FUSED MoE Reduce + Gated Shared Add + Post-MLP HC Combine + Next Layer hc_norm!
            // (Eliminates 40 launches + 40 full-GPU barriers + m_out DRAM traffic!)
            LamqBufRef nxt_norm{sb, 0, 0};
            bool do_nxt_norm = false;
            if (li + 1u < eng->n_layers) {
                if (!eng->layers[li + 1u].has_ple) {
                    nxt_norm = eng->layers[li + 1u].attn_hc.hc_norm;
                    do_nxt_norm = true;
                }
            } else if (need_final_norm) {
                nxt_norm = eng->final_mixer.hc_norm;
                do_nxt_norm = true;
            }
            {
                // Split MLX uses _hc_combine_c without a following norm. It rounds
                // the injection product to BF16 before adding the residual.
                const bool round_injection = bl.split.is_split && !do_nxt_norm;
                Q4Dims cfg{T, do_nxt_norm ? 1u : 0u, round_injection ? 1u : 0u, 0u};
                const bool use_sh = (T >= 4u && eng->p_moe_reduce_hc_combine_norm_shared != nil);
                pass.set_pso(use_sh ? eng->p_moe_reduce_hc_combine_norm_shared : eng->p_moe_reduce_hc_combine_norm);
                pass.set_buf(0, sb, eng->scr.dn_out);
                pass.set_buf(1, sb, eng->scr.r_topw);
                pass.set_buf(2, sb, eng->scr.sh_dn);
                pass.set_buf(3, sb, eng->scr.sh_gate);
                pass.set_buf(4, sb, h_cur_off);
                pass.set_buf(5, sb, eng->scr.hc_inj);
                pass.set_buf(6, nxt_norm);
                pass.set_buf(7, sb, h_nxt_off);
                pass.set_buf(8, sb, eng->scr.h_norm);
                pass.set_bytes(9, &cfg, sizeof(cfg));
                pass.dispatch_tgs(MTLSizeMake(use_sh ? T : (T * 4u), 1, 1), MTLSizeMake(256, 1, 1));
                barrier();
                std::swap(h_cur_off, h_nxt_off);
                h_norm_valid = do_nxt_norm;
            }

            timer.mark(pass, timer.out && timer.out->detailed ? "moe_reduce_norm" : "moe");
            if (li == 0u && async_ple_2cb) {
                // Commit Embed + Layer 0 asynchronously on CB0, then encode Layers 1..39 + LMHead on CB1
                // concurrently with BOTH GPU Layer 0 AND the background CPU PLE read!
                if (pass.commit_async() != 0) return -20;
                const uint64_t l0_sig = pass.async_sig;
                if (!pass.begin_chained(eng->ctx, l0_sig, !eng->use_serial)) {
                    pass.wait();
                    return -12;
                }
                cb1_chained = true;
                timer.mark(pass, "inter_cb_gap");
            } else if (li == 0u && async_ple_split) {
                if (pass.commit_and_wait() != 0) return -20;
                total_gpu_ms += eng->ctx->last_gpu_ms;
                if (args->ple_fill_cb(args->ple_fill_user, io_base + eng->io_ple_off) != 0) return -26;
                if (!pass.begin(eng->ctx, !eng->use_serial)) return -12;
            }
        }

        // Optional wide_h_out copy [T, 8192] (for Native MTP!)
        if (b_wide.buf != nil) {
            Q4Dims cfg{T, 8192u, 8192u, 0u};
            pass.set_pso(eng->p_copy_strided);
            pass.set_buf(0, sb, h_cur_off);
            pass.set_buf(1, b_wide);
            pass.set_bytes(2, &cfg, sizeof(cfg));
            pass.dispatch_tgs(MTLSizeMake(32, T, 1), MTLSizeMake(256, 1, 1));
        }

        // --- Final Mixer + 248K LM Head ---
        if (need_final_norm) {
            eng->encode_hc(pass, eng->final_mixer, T, sb, eng->scr.h_norm, eng->scr.h_final, eng->scr.hc_inj);
            barrier();

            timer.mark(pass, "wide_final_hc");
            if (b_finh.buf != nil) {
                Q4Dims cfg{T, 2048u, 2048u, 0u};
                pass.set_pso(eng->p_copy_strided);
                pass.set_buf(0, sb, eng->scr.h_final);
                pass.set_buf(1, b_finh);
                pass.set_bytes(2, &cfg, sizeof(cfg));
                pass.dispatch_tgs(MTLSizeMake(8, T, 1), MTLSizeMake(256, 1, 1));
            }
            if (b_aux.buf != nil && args->aux_capture_final != 0u) {
                Q4Dims cfg{T, 2048u, aux_total_slots * 2048u, aux_cur_slot * 2048u};
                pass.set_pso(eng->p_copy_strided);
                pass.set_buf(0, sb, eng->scr.h_final);
                pass.set_buf(1, b_aux);
                pass.set_bytes(2, &cfg, sizeof(cfg));
                pass.dispatch_tgs(MTLSizeMake(8, T, 1), MTLSizeMake(256, 1, 1));
            }

            bool used_cert_pruned = false;
            uint32_t cert_out_mode = 0u;
            if (args->logits_mode != 0u && b_logits.buf != nil) {
                const uint32_t T_lm = (args->logits_mode == 1u) ? 1u : T;
                const NSUInteger hf_off = eng->scr.h_final + ((args->logits_mode == 1u) ? (NSUInteger)(T - 1u) * 2048u * 2u : 0u);
                const auto &bh = eng->lm_head;

                const bool has_cert = (bh.tail_n_mats > 0u);
                const bool want_sample = (args->sample_mode == 1u) &&
                    (args->sample_top_k >= 1u && args->sample_top_k <= 64u) && (args->logits_out.ptr == 0u);
                const bool want_cert_sample = has_cert && want_sample;
                const bool want_cert_greedy = has_cert && !want_cert_sample &&
                    (args->compute_argmax != 0u) && (args->logits_out.ptr == 0u);

                if (want_cert_sample || want_cert_greedy) {
                    used_cert_pruned = true;
                    cert_out_mode = want_cert_sample ? 2u : 0u;
                    const uint32_t K = want_cert_sample ? args->sample_top_k : 1u;
                    const float fcfg[4] = {args->sample_temp, args->sample_top_p, args->sample_min_p, 0.0f};
                    eng->encode_cert4p1_pruned(
                        pass, sb, iob, hf_off, T_lm,
                        bh.n_mats, bh.m1, bh.stage_pso, bh.stage_sg, bh.stage_ntg,
                        bh.tail_n_mats, bh.tail_m,
                        K, cert_out_mode, want_cert_sample ? args->sample_write_q : 0u, 1u,
                        want_cert_sample ? args->sample_u : nullptr, fcfg,
                        iob, eng->io_topk_ids_off, iob, eng->io_topk_probs_off,
                        false, false, 0u, 0u, 0u, timer.out ? &timer : nullptr
                    );
                } else if (has_cert) {
                    eng->encode_cert4p1_full(
                        pass, sb, b_logits, hf_off, T_lm,
                        bh.n_mats, bh.m1, bh.stage_pso, bh.stage_sg, bh.stage_ntg,
                        bh.tail_n_mats, bh.tail_m, bh.vocab_size, 1u
                    );
                    if (args->compute_argmax != 0u) {
                        barrier();
                        Q4Dims cfg{T_lm, bh.vocab_size, 64u, 0u};
                        pass.set_pso(eng->p_argmax_part);
                        pass.set_buf(0, b_logits);
                        pass.set_buf(1, iob, eng->io_amx_pids_off);
                        pass.set_buf(2, iob, eng->io_amx_pvals_off);
                        pass.set_bytes(3, &cfg, sizeof(cfg));
                        pass.dispatch_tgs(MTLSizeMake(64, T_lm, 1), MTLSizeMake(256, 1, 1));
                        barrier();
                        pass.set_pso(eng->p_argmax_reduce);
                        pass.set_buf(0, iob, eng->io_amx_pids_off);
                        pass.set_buf(1, iob, eng->io_amx_pvals_off);
                        pass.set_buf(2, iob, eng->io_amx_ids_off);
                        pass.set_buf(3, iob, eng->io_amx_vals_off);
                        pass.set_bytes(4, &cfg, sizeof(cfg));
                        pass.dispatch_tgs(MTLSizeMake(T_lm, 1, 1), MTLSizeMake(64, 1, 1));
                    }
                } else {
                    for (uint32_t t0 = 0u; t0 < T_lm; t0 += 8u) {
                        const uint32_t tc = std::min<uint32_t>(8u, T_lm - t0);
                        {
                            Q4Dims d{tc, bh.m0, 2048u, 0u};
                            pass.set_pso(bh.b0_is_bf16 ? eng->p_lm_bf16[tc - 1u] : eng->p_lm_fp16[tc - 1u]);
                            pass.set_buf(0, sb, hf_off + (NSUInteger)t0 * 2048u * 2u);
                            pass.set_buf(1, bh.b0_dense);
                            pass.set_buf(2, sb, eng->scr.lm_y0 + (NSUInteger)t0 * bh.m0 * 4u);
                            pass.set_bytes(3, &d, sizeof(d));
                            pass.dispatch_tgs(MTLSizeMake((bh.m0 + 7u) / 8u, 1, 1), MTLSizeMake(128, 1, 1));
                        }
                        {
                            Q4Dims d{tc, 0u, 0u, 0u};
                            pass.set_pso(eng->p_rht2048_multi);
                            pass.set_buf(0, sb, hf_off + (NSUInteger)t0 * 2048u * 2u);
                            pass.set_buf(1, bh.s_in);
                            pass.set_buf(2, sb, eng->scr.lm_xr);
                            pass.set_bytes(3, &d, sizeof(d));
                            pass.dispatch_tgs(MTLSizeMake(bh.n_mats * tc, 1, 1), MTLSizeMake(256, 1, 1));
                        }
                        barrier();

                        {
                            const uint32_t sg = bh.stage_sg[tc - 1u];
                            const uint32_t ntg = bh.stage_ntg[tc - 1u];
                            uint32_t meta[3] = {bh.m1, bh.n_mats, ntg};
                            pass.set_pso(bh.stage_pso[tc - 1u]);
                            pass.set_buf(0, sb, eng->scr.lm_xr);
                            pass.set_buf(1, bh.codes);
                            pass.set_buf(2, bh.scales);
                            pass.set_buf(3, bh.levels);
                            pass.set_buf(4, bh.dims);
                            for (int i = 0; i < 7; ++i) {
                                pass.set_buf((NSUInteger)(5 + i), bh.luts[i]);
                            }
                            pass.set_bytes(12, meta, sizeof(meta));
                            pass.set_buf(13, sb, eng->scr.lm_y1 + (NSUInteger)t0 * bh.m1 * 4u);
                            pass.dispatch_tgs(MTLSizeMake(ntg, 1, 1), MTLSizeMake(sg * 32u, 1, 1));
                            barrier();
                        }
                    }

                    {
                        Q4Dims cfg{T_lm, bh.vocab_size, bh.m0, bh.m1};
                        pass.set_pso(eng->p_lm_scatter);
                        pass.set_buf(0, sb, eng->scr.lm_y0);
                        pass.set_buf(1, sb, eng->scr.lm_y1);
                        pass.set_buf(2, bh.inv_perm);
                        pass.set_buf(3, b_logits);
                        pass.set_bytes(4, &cfg, sizeof(cfg));
                        pass.dispatch_tgs(MTLSizeMake((bh.vocab_size + 255u) / 256u, T_lm, 1), MTLSizeMake(256, 1, 1));
                    }
                    if (args->compute_argmax != 0u) {
                        barrier();
                        Q4Dims cfg{T_lm, bh.vocab_size, 64u, 0u};
                        pass.set_pso(eng->p_argmax_part);
                        pass.set_buf(0, b_logits);
                        pass.set_buf(1, iob, eng->io_amx_pids_off);
                        pass.set_buf(2, iob, eng->io_amx_pvals_off);
                        pass.set_bytes(3, &cfg, sizeof(cfg));
                        pass.dispatch_tgs(MTLSizeMake(64, T_lm, 1), MTLSizeMake(256, 1, 1));
                        barrier();
                        pass.set_pso(eng->p_argmax_reduce);
                        pass.set_buf(0, iob, eng->io_amx_pids_off);
                        pass.set_buf(1, iob, eng->io_amx_pvals_off);
                        pass.set_buf(2, iob, eng->io_amx_ids_off);
                        pass.set_buf(3, iob, eng->io_amx_vals_off);
                        pass.set_bytes(4, &cfg, sizeof(cfg));
                        pass.dispatch_tgs(MTLSizeMake(T_lm, 1, 1), MTLSizeMake(64, 1, 1));
                    }
                    if (want_sample) {
                        cert_out_mode = 2u;
                        eng->encode_full_sample(pass, sb, iob, b_logits, T_lm, bh.vocab_size, *args);
                    }
                }
            }

            timer.mark(pass, used_cert_pruned ? "cert_merge" : "lm_head");
            if (cb1_chained) {
                if (args->ple_fill_cb(args->ple_fill_user, io_base + eng->io_ple_off) != 0) {
                    pass.discard();
                    return -26;
                }
            }
            int rc = pass.commit_and_wait();
            if (rc != 0) return -20;
            remember_delta();
            if (timer.out) {
                const auto *plan = (const uint32_t *)((const uint8_t *)sb.contents + eng->scr.moe_f456_plan);
                for (uint32_t i = 0; i < timer.out->routed_layers * 12u; ++i)
                    timer.out->units[i % 12u] += plan[48u + 12u * 512u + i];
                if (used_cert_pruned && eng->lm_head.tail_n_mats > 0u) {
                    const uint32_t *counts = (const uint32_t *)((const uint8_t *)sb.contents + eng->scr.cert_surv_cnt);
                    timer.out->candidates = counts[16];
                    std::memcpy(timer.out->survivors, counts, (args->logits_mode == 1u ? 1u : T) * 4u);
                }
            }
            if (eng->is_split) {
                total_gpu_ms += eng->ctx->last_gpu_ms;
                eng->ctx->last_gpu_ms = total_gpu_ms;
                args->split_cold_misses_out = total_cold_misses;
                args->split_cold_bytes_out = total_cold_bytes;
            }

            if (used_cert_pruned) {
                const uint32_t T_lm = (args->logits_mode == 1u) ? 1u : T;
                const uint32_t *ovf = (const uint32_t *)(io_base + eng->io_cert_ovf_off);
                bool any_ovf = false;
                for (uint32_t t = 0u; t < T_lm; ++t) if (ovf[t] != 0u) any_ovf = true;
                if (any_ovf) {
                    if (timer.out) timer.out->overflow = 1u;
                    // Rare pathological overflow fallback (e.g., all-constant synthetic logits):
                    // lm_y0, lm_y1, and lm_xr_tail are STILL resident in scratch!
                    const auto &bh = eng->lm_head;
                    LamqMtl4Pass fb;
                    if (!fb.begin(eng->ctx, !eng->use_serial)) return -21;
                    timer.mark(fb, "inter_cb_gap");
                    if (T_lm <= 8u) {
                        uint32_t fm[5] = {bh.tail_m, bh.tail_n_mats, bh.vocab_size, bh.m0 + bh.m1, 1u};
                        fb.set_pso(eng->p_cert_full[T_lm - 1u]);
                        fb.set_buf(0, sb, eng->scr.lm_xr_tail);
                        fb.set_buf(1, bh.tail_hi4);
                        fb.set_buf(2, bh.tail_lo1);
                        fb.set_buf(3, bh.tail_scales);
                        fb.set_buf(4, bh.tail_lut32);
                        fb.set_buf(5, bh.tail_mat_ends);
                        fb.set_buf(6, bh.tail_to_vocab);
                        fb.set_buf(7, b_logits);
                        fb.set_bytes(8, fm, sizeof(fm));
                        fb.dispatch_tgs(MTLSizeMake((bh.tail_m + 15u) / 16u, 1, 1), MTLSizeMake(256, 1, 1));
                    } else {
                        const NSUInteger hf_off = (args->logits_mode == 1u)
                            ? (eng->scr.h_final + (NSUInteger)(T - 1u) * 2048u * 2u)
                            : eng->scr.h_final;
                        for (uint32_t t0 = 0u; t0 < T_lm; t0 += 8u) {
                            const uint32_t tc = std::min<uint32_t>(8u, T_lm - t0);
                            Q4Dims rd{tc, 0u, 0u, 0u};
                            fb.set_pso(eng->p_rht2048_multi);
                            fb.set_buf(0, sb, hf_off + (NSUInteger)t0 * 2048u * 2u);
                            fb.set_buf(1, bh.tail_s_in);
                            fb.set_buf(2, sb, eng->scr.lm_xr_tail);
                            fb.set_bytes(3, &rd, sizeof(rd));
                            fb.dispatch_tgs(MTLSizeMake(bh.tail_n_mats * tc, 1, 1), MTLSizeMake(256, 1, 1));
                            fb.barrier();
                            uint32_t fm[5] = {bh.tail_m, bh.tail_n_mats, bh.vocab_size, bh.m0 + bh.m1, 1u};
                            fb.set_pso(eng->p_cert_full[tc - 1u]);
                            fb.set_buf(0, sb, eng->scr.lm_xr_tail);
                            fb.set_buf(1, bh.tail_hi4);
                            fb.set_buf(2, bh.tail_lo1);
                            fb.set_buf(3, bh.tail_scales);
                            fb.set_buf(4, bh.tail_lut32);
                            fb.set_buf(5, bh.tail_mat_ends);
                            fb.set_buf(6, bh.tail_to_vocab);
                            fb.set_buf(7, b_logits.buf, b_logits.offset + (NSUInteger)t0 * bh.vocab_size * 4u);
                            fb.set_bytes(8, fm, sizeof(fm));
                            fb.dispatch_tgs(MTLSizeMake((bh.tail_m + 15u) / 16u, 1, 1), MTLSizeMake(256, 1, 1));
                            if (t0 + 8u < T_lm) fb.barrier();
                        }
                    }
                    {
                        const bool use_pq6 = (bh.pre_q6.kind == Q4_LIN_Q6 && bh.pre_q6.M == (bh.m0 + bh.m1) && bh.pre_q6.K == 2048u);
                        uint32_t sm[5] = {T_lm, bh.vocab_size, use_pq6 ? 0u : bh.m0, use_pq6 ? bh.pre_q6.M : bh.m1, 1u};
                        fb.set_pso(eng->p_cert_scatter_pre);
                        fb.set_buf(0, sb, eng->scr.lm_y0);
                        fb.set_buf(1, sb, eng->scr.lm_y1);
                        fb.set_buf(2, bh.top_to_vocab);
                        fb.set_buf(3, b_logits);
                        fb.set_bytes(4, sm, sizeof(sm));
                        fb.dispatch_tgs(MTLSizeMake((bh.m0 + bh.m1 + 255u) / 256u, T_lm, 1), MTLSizeMake(256, 1, 1));
                    }
                    if (cert_out_mode == 0u) {
                        fb.barrier();
                        Q4Dims cfg{T_lm, bh.vocab_size, 64u, 0u};
                        fb.set_pso(eng->p_argmax_part);
                        fb.set_buf(0, b_logits);
                        fb.set_buf(1, iob, eng->io_amx_pids_off);
                        fb.set_buf(2, iob, eng->io_amx_pvals_off);
                        fb.set_bytes(3, &cfg, sizeof(cfg));
                        fb.dispatch_tgs(MTLSizeMake(64, T_lm, 1), MTLSizeMake(256, 1, 1));
                        fb.barrier();
                        fb.set_pso(eng->p_argmax_reduce);
                        fb.set_buf(0, iob, eng->io_amx_pids_off);
                        fb.set_buf(1, iob, eng->io_amx_pvals_off);
                        fb.set_buf(2, iob, eng->io_amx_ids_off);
                        fb.set_buf(3, iob, eng->io_amx_vals_off);
                        fb.set_bytes(4, &cfg, sizeof(cfg));
                        fb.dispatch_tgs(MTLSizeMake(T_lm, 1, 1), MTLSizeMake(64, 1, 1));
                    } else {
                        eng->encode_full_sample(fb, sb, iob, b_logits, T_lm, bh.vocab_size, *args);
                    }
                    timer.mark(fb, "cert_fallback");
                    if (fb.commit_and_wait() != 0) return -22;
                }
            }
            timer.resolve();
            if (cert_out_mode == 2u) {
                const uint32_t T_lm = args->logits_mode == 1u ? 1u : T;
                const uint32_t *toks = (const uint32_t *)(io_base + eng->io_amx_ids_off);
                const float *prs = (const float *)(io_base + eng->io_amx_vals_off);
                const uint32_t *qcnt = (const uint32_t *)(io_base + eng->io_cert_qcnt_off);
                for (uint32_t t = 0u; t < T_lm; ++t) {
                    args->sample_tok_out[t] = toks[t];
                    args->sample_prob_out[t] = prs[t];
                    args->sample_q_cnt_out[t] = qcnt[t];
                }
                return 0;
            }
            if (args->compute_argmax != 0u && args->logits_mode != 0u) {
                const uint32_t T_lm = (args->logits_mode == 1u) ? 1u : T;
                const uint32_t *amx = (const uint32_t *)(io_base + eng->io_amx_ids_off);
                for (uint32_t t = 0u; t < T_lm; ++t) args->argmax_out[t] = amx[t];
            }
            return 0;
        }

        if (cb1_chained) {
            if (args->ple_fill_cb(args->ple_fill_user, io_base + eng->io_ple_off) != 0) {
                pass.discard();
                return -26;
            }
        }
        timer.mark(pass, "output");
        int rc = pass.commit_and_wait();
        if (rc == 0) {
            remember_delta();
            timer.resolve();
        }
        if (rc == 0 && eng->is_split) {
            total_gpu_ms += eng->ctx->last_gpu_ms;
            eng->ctx->last_gpu_ms = total_gpu_ms;
            args->split_cold_misses_out = total_cold_misses;
            args->split_cold_bytes_out = total_cold_bytes;
        }
        return (rc == 0) ? 0 : -20;
    }
}

static int q4_encode_rollback(
    Q4NativeEngine *eng,
    LamqMtl4Pass &pass,
    const Q4CacheDesc *cache,
    uint32_t n_keep,
    uint32_t start_pos,
    uint32_t gdn_write_off = 0u,
    bool defer_gdn = false
) {
    if (!eng->rb_buf || !cache) return -1;
    for (uint32_t li = 0; li < eng->n_layers; ++li) {
        const auto &bl = eng->layers[li];
        if (bl.has_ple) {
            auto c_pc = eng->ctx->wrap(cache->ple_conv[li], true);
            if (!c_pc.buf) return -2;
            Q4Dims cfg{n_keep, 0u, 0u, 0u};
            pass.set_pso(eng->p_ple_rb);
            pass.set_buf(0, eng->rb_buf, eng->rb.ple_prev_conv + (size_t)bl.ple_slot * eng->rb.ple_conv_stride);
            pass.set_buf(1, eng->rb_buf, eng->rb.ple_gvn_hist + (size_t)bl.ple_slot * eng->rb.ple_gvn_stride);
            pass.set_buf(2, c_pc);
            pass.set_bytes(3, &cfg, sizeof(cfg));
            pass.dispatch_tgs(MTLSizeMake(32, 1, 1), MTLSizeMake(256, 1, 1));
        }
        if (!bl.is_full_attn) {
            auto c_gc = eng->ctx->wrap(cache->gdn_conv[li], true);
            if (!c_gc.buf) return -3;
            {
                Q4Dims cfg{n_keep, 0u, 0u, 0u};
                pass.set_pso(eng->p_gdn_conv_rb);
                pass.set_buf(0, eng->rb_buf, eng->rb.gdn_prev_conv + (size_t)bl.gdn_slot * eng->rb.gdn_conv_stride);
                pass.set_buf(1, eng->rb_buf, eng->rb.gdn_qkv_hist + (size_t)bl.gdn_slot * eng->rb.gdn_qkv_stride);
                pass.set_buf(2, c_gc);
                pass.set_bytes(3, &cfg, sizeof(cfg));
                pass.dispatch_tgs(MTLSizeMake(32, 1, 1), MTLSizeMake(256, 1, 1));
            }
            if (!defer_gdn) {
                auto c_gr = eng->ctx->wrap(cache->gdn_rec[li], true);
                auto c_ga = eng->ctx->wrap(cache->gdn_rec_alt[li], true);
                if (!c_gr.buf) return -3;
                if (!c_ga.buf) c_ga = c_gr;
                // Only the recurrent state spans rounds. Convolution history starts at this block.
                const uint32_t carried = gdn_write_off & 15u;
                Q4GdnCfg cfg = q4_make_gdn_cfg(n_keep + carried, 1u, gdn_write_off - carried, 0u, nullptr);
                pass.set_pso(eng->p_gdn_step);
                pass.set_buf(0, eng->rb_buf, eng->rb.gdn_x_hist + (size_t)bl.gdn_slot * eng->rb.gdn_x_stride);
                pass.set_buf(1, eng->rb_buf, eng->rb.gdn_ab_hist + (size_t)bl.gdn_slot * eng->rb.gdn_ab_stride);
                pass.set_buf(2, bl.gdn_A_exp_neg);
                pass.set_buf(3, bl.gdn_dt_bias);
                pass.set_buf(4, c_gr);
                pass.set_buf(5, c_gr);
                pass.set_buf(6, c_ga);
                pass.set_bytes(7, &cfg, sizeof(cfg));
                pass.set_buf(8, eng->rb_buf, eng->rb.gdn_updates + (size_t)bl.gdn_slot * eng->rb.gdn_update_stride);
                pass.dispatch_tgs(MTLSizeMake(1, 4, 32), MTLSizeMake(32, 8, 1));
            }
        } else {
            auto c_qr = eng->ctx->wrap(cache->qsa_k_raw[li], true);
            if (!c_qr.buf) return -4;
            Q4Dims cfg{n_keep, start_pos, cache->raw_ring, 0u};
            pass.set_pso(eng->p_qsa_raw_rb);
            pass.set_buf(0, eng->rb_buf, eng->rb.qsa_prev_ring + (size_t)bl.qsa_slot * eng->rb.qsa_ring_stride);
            pass.set_buf(1, eng->rb_buf, eng->rb.qsa_ik_hist + (size_t)bl.qsa_slot * eng->rb.qsa_ik_stride);
            pass.set_buf(2, c_qr);
            pass.set_bytes(3, &cfg, sizeof(cfg));
            pass.dispatch_tgs(MTLSizeMake(1, 1, 1), MTLSizeMake(128, 1, 1));
        }
    }
    return 0;
}

int q4_engine_rollback_ex(
    Q4NativeEngine *eng,
    const Q4CacheDesc *cache,
    uint32_t n_keep,
    uint32_t gdn_write_off,
    uint32_t start_pos
) {
    if (!eng || !eng->model_bound || !cache || !eng->rb_buf || n_keep == 0u || n_keep > 16u || gdn_write_off + n_keep > 32u) return -1;
    @autoreleasepool {
        LamqMtl4Pass pass;
        if (!pass.begin(eng->ctx, !eng->use_serial)) return -9;
        int rc = q4_encode_rollback(eng, pass, cache, n_keep, start_pos, gdn_write_off, false);
        if (rc != 0) { pass.commit_and_wait(); return rc; }
        return (pass.commit_and_wait() == 0) ? 0 : -10;
    }
}

int q4_engine_rollback(Q4NativeEngine *eng, const Q4CacheDesc *cache, uint32_t n_keep, uint32_t start_pos) {
    return q4_engine_rollback_ex(eng, cache, n_keep, 0u, start_pos);
}

int q4_engine_flush_gdn_path(Q4NativeEngine *eng, const Q4CacheDesc *cache, const uint32_t *slots, uint32_t n_pending) {
    if (!eng || !eng->model_bound || !cache || !eng->rb_buf || !slots || n_pending == 0u || n_pending > 16u) return -1;
    @autoreleasepool {
        uint32_t path_meta[17] = {n_pending, 0};
        for (uint32_t i = 0u; i < n_pending; ++i) {
            if (slots[i] >= 32u) return -2;
            path_meta[1u + i] = slots[i];
        }
        LamqMtl4Pass pass;
        if (!pass.begin(eng->ctx, !eng->use_serial)) return -9;
        for (uint32_t li = 0; li < eng->n_layers; ++li) {
            const auto &bl = eng->layers[li];
            if (bl.is_full_attn) continue;
            auto c_gr = eng->ctx->wrap(cache->gdn_rec[li], true);
            if (!c_gr.buf) { pass.commit_and_wait(); return -3; }
            pass.set_pso(eng->p_gdn_step_path);
            pass.set_buf(0, eng->rb_buf, eng->rb.gdn_x_hist + (size_t)bl.gdn_slot * eng->rb.gdn_x_stride);
            pass.set_buf(1, eng->rb_buf, eng->rb.gdn_ab_hist + (size_t)bl.gdn_slot * eng->rb.gdn_ab_stride);
            pass.set_buf(2, bl.gdn_A_exp_neg);
            pass.set_buf(3, bl.gdn_dt_bias);
            pass.set_buf(4, c_gr);
            pass.set_bytes(5, path_meta, sizeof(path_meta));
            pass.dispatch_tgs(MTLSizeMake(1, 16, 32), MTLSizeMake(32, 8, 1));
        }
        return (pass.commit_and_wait() == 0) ? 0 : -10;
    }
}

int q4_engine_flush_gdn(Q4NativeEngine *eng, const Q4CacheDesc *cache, uint32_t n_pending) {
    if (n_pending == 0u || n_pending > 16u) return -1;
    uint32_t seq[16];
    for (uint32_t i = 0u; i < n_pending; ++i) seq[i] = i;
    return q4_engine_flush_gdn_path(eng, cache, seq, n_pending);
}

static int q4_encode_commit_tree(
    Q4NativeEngine *eng,
    LamqMtl4Pass &pass,
    const Q4CacheDesc *cache,
    const uint32_t *path_nodes,
    uint32_t n_keep,
    uint32_t start_pos,
    uint32_t is_linear_prefix,
    uint32_t gdn_write_off = 0u,
    bool defer_gdn = false
) {
    if (!eng->rb_buf || !cache || !path_nodes || n_keep == 0u || n_keep > 16u) return -1;
    auto b_cos = eng->ctx->wrap(cache->cos_table, true);
    auto b_sin = eng->ctx->wrap(cache->sin_table, true);
    if (!b_cos.buf || !b_sin.buf) return -2;
    id<MTLBuffer> sb = eng->ctx->ensure_scratch(eng->scr.total_bytes);

    uint32_t path_meta[17] = {n_keep, 0};
    uint32_t gdn_path_meta[17] = {n_keep, 0};
    for (uint32_t s = 0u; s < n_keep; ++s) {
        if (path_nodes[s] >= 16u || gdn_write_off + path_nodes[s] >= 32u) return -1;
        path_meta[1u + s] = path_nodes[s];
        gdn_path_meta[1u + s] = gdn_write_off + path_nodes[s];
    }

    for (uint32_t li = 0; li < eng->n_layers; ++li) {
        const auto &bl = eng->layers[li];
        if (bl.has_ple) {
            auto c_pc = eng->ctx->wrap(cache->ple_conv[li], true);
            if (!c_pc.buf) return -3;
            pass.set_pso(eng->p_ple_commit_path);
            pass.set_buf(0, eng->rb_buf, eng->rb.ple_prev_conv + (size_t)bl.ple_slot * eng->rb.ple_conv_stride);
            pass.set_buf(1, eng->rb_buf, eng->rb.ple_gvn_hist + (size_t)bl.ple_slot * eng->rb.ple_gvn_stride);
            pass.set_buf(2, c_pc);
            pass.set_bytes(3, path_meta, sizeof(path_meta));
            pass.dispatch_tgs(MTLSizeMake(32, 1, 1), MTLSizeMake(256, 1, 1));
        }
        if (!bl.is_full_attn) {
            auto c_gc = eng->ctx->wrap(cache->gdn_conv[li], true);
            if (!c_gc.buf) return -4;
            {
                pass.set_pso(eng->p_gdn_conv_commit_path);
                pass.set_buf(0, eng->rb_buf, eng->rb.gdn_prev_conv + (size_t)bl.gdn_slot * eng->rb.gdn_conv_stride);
                pass.set_buf(1, eng->rb_buf, eng->rb.gdn_qkv_hist + (size_t)bl.gdn_slot * eng->rb.gdn_qkv_stride);
                pass.set_buf(2, c_gc);
                pass.set_bytes(3, path_meta, sizeof(path_meta));
                pass.dispatch_tgs(MTLSizeMake(32, 1, 1), MTLSizeMake(256, 1, 1));
            }
            if (!defer_gdn) {
                auto c_gr = eng->ctx->wrap(cache->gdn_rec[li], true);
                if (!c_gr.buf) return -4;
                pass.set_pso(eng->p_gdn_step_path);
                pass.set_buf(0, eng->rb_buf, eng->rb.gdn_x_hist + (size_t)bl.gdn_slot * eng->rb.gdn_x_stride);
                pass.set_buf(1, eng->rb_buf, eng->rb.gdn_ab_hist + (size_t)bl.gdn_slot * eng->rb.gdn_ab_stride);
                pass.set_buf(2, bl.gdn_A_exp_neg);
                pass.set_buf(3, bl.gdn_dt_bias);
                pass.set_buf(4, c_gr);
                pass.set_bytes(5, gdn_path_meta, sizeof(gdn_path_meta));
                pass.dispatch_tgs(MTLSizeMake(1, 16, 32), MTLSizeMake(32, 8, 1));
            }
        } else {
            auto c_qr = eng->ctx->wrap(cache->qsa_k_raw[li], true);
            auto c_qc = eng->ctx->wrap(cache->qsa_k_cmp[li], true);
            if (!c_qr.buf || !c_qc.buf) return -5;
            if (!is_linear_prefix) {
                auto c_kc = eng->ctx->wrap(cache->k_cache[li], true);
                auto c_vc = eng->ctx->wrap(cache->v_cache[li], true);
                if (!c_kc.buf || !c_vc.buf) return -6;
                LamqBufRef c_ks{sb, 0, 0}, c_kb{sb, 0, 0}, c_vs{sb, 0, 0}, c_vb{sb, 0, 0};
                if (cache->kv_bits != 0u) {
                    c_ks = eng->ctx->wrap(cache->k_scale[li], true);
                    c_kb = eng->ctx->wrap(cache->k_bias[li], true);
                    c_vs = eng->ctx->wrap(cache->v_scale[li], true);
                    c_vb = eng->ctx->wrap(cache->v_bias[li], true);
                    if (!c_ks.buf || !c_kb.buf || !c_vs.buf || !c_vb.buf) return -7;
                }
                uint32_t cmeta[20] = {n_keep, start_pos, cache->cap, cache->kv_bits, 0};
                for (uint32_t s = 0u; s < n_keep; ++s) cmeta[4u + s] = path_nodes[s];
                pass.set_pso(eng->p_qsa_compact_kv_path);
                pass.set_buf(0, c_kc);
                pass.set_buf(1, c_ks);
                pass.set_buf(2, c_kb);
                pass.set_buf(3, c_vc);
                pass.set_buf(4, c_vs);
                pass.set_buf(5, c_vb);
                pass.set_bytes(6, cmeta, sizeof(cmeta));
                pass.dispatch_tgs(MTLSizeMake(2, 1, 1), MTLSizeMake(256, 1, 1));
            }
            {
                uint32_t ikm[19] = {n_keep, start_pos, cache->raw_ring, 0};
                for (uint32_t s = 0u; s < n_keep; ++s) ikm[3u + s] = path_nodes[s];
                eng->qsa_keys[bl.qsa_slot].invalidate(start_pos);
                pass.set_pso(eng->p_qsa_commit_ik_path);
                pass.set_buf(0, eng->rb_buf, eng->rb.qsa_ik_hist + (size_t)bl.qsa_slot * eng->rb.qsa_ik_stride);
                pass.set_buf(1, bl.qsa_idx_k_norm);
                pass.set_buf(2, b_cos);
                pass.set_buf(3, b_sin);
                pass.set_buf(4, c_qr);
                pass.set_buf(5, c_qc);
                pass.set_bytes(6, ikm, sizeof(ikm));
                pass.dispatch_tgs(MTLSizeMake(1, 1, 1), MTLSizeMake(128, 1, 1));
            }
        }
    }
    return 0;
}

int q4_engine_commit_tree(
    Q4NativeEngine *eng,
    const Q4CacheDesc *cache,
    const uint32_t *path_nodes,
    uint32_t n_keep,
    uint32_t start_pos,
    uint32_t is_linear_prefix
) {
    if (!eng || !eng->model_bound || !cache || !eng->rb_buf || !path_nodes || n_keep == 0u || n_keep > 16u) return -1;
    @autoreleasepool {
        LamqMtl4Pass pass;
        if (!pass.begin(eng->ctx, !eng->use_serial)) return -9;
        int rc = q4_encode_commit_tree(eng, pass, cache, path_nodes, n_keep, start_pos, is_linear_prefix);
        if (rc != 0) { pass.commit_and_wait(); return rc; }
        return (pass.commit_and_wait() == 0) ? 0 : -10;
    }
}

double q4_engine_last_gpu_ms(const Q4NativeEngine *eng) {
    return (eng && eng->ctx) ? eng->ctx->last_gpu_ms : 0.0;
}

uint64_t q4_engine_scratch_bytes(const Q4NativeEngine *eng) {
    if (!eng || !eng->ctx) return 0;
    uint64_t total = eng->ctx->scratch_cap + eng->rb_cap + eng->io_cap;
    for (const auto &index : eng->qsa_keys) total += index.buf.length;
    return total;
}

int q4_engine_test_qsa_score(
    Q4NativeEngine *eng,
    uint32_t T,
    uint32_t start_pos,
    uint32_t tree,
    LamqPtrView query_bf16,
    LamqPtrView groups_bf16,
    LamqPtrView scores_f32,
    LamqPtrView ids_u32
) {
    if (!eng || !eng->ctx || T == 0u || T > 16u || start_pos > UINT32_MAX - T) return -1;
    const uint32_t n = (start_pos + (tree ? 0u : T)) / 4u;
    if (n == 0u || query_bf16.nbytes < T * 1024u || groups_bf16.nbytes < (size_t)n * 256u ||
        scores_f32.nbytes < (size_t)T * n * 4u) return -1;
    @autoreleasepool {
        auto query = eng->ctx->wrap_fresh(query_bf16);
        auto groups = eng->ctx->wrap_fresh(groups_bf16);
        auto scores = eng->ctx->wrap_fresh(scores_f32);
        const bool select = ids_u32.nbytes != 0;
        if (select && (n < 512u || ids_u32.nbytes < T * 512u * 4u)) return -1;
        auto ids = select ? eng->ctx->wrap_fresh(ids_u32) : LamqBufRef{};
        auto sb = eng->ctx->ensure_scratch(eng->scr.total_bytes);
        if (!query.buf || !groups.buf || !scores.buf || !sb || (select && !ids.buf)) return -2;
        LamqMtl4Pass pass;
        if (!pass.begin(eng->ctx)) return -3;
        Q4ScreenKeys index;
        const bool screen = eng->encode_qsa_score(pass, {T, start_pos, n, tree}, query, groups, scores, sb,
            select && eng->use_qsa_screen(T, n, 512u) ? &index : nullptr);
        if (select) {
            pass.barrier();
            eng->encode_qsa_topk(pass, T, n, 512u, scores, ids, sb, screen);
        }
        const int result = pass.commit_and_wait();
        eng->ctx->remove_resident_dynamic(index.buf);
        return result;
    }
}

int q4_engine_test_topk(
    Q4NativeEngine *eng,
    uint32_t T,
    uint32_t n_groups,
    uint32_t keep,
    LamqPtrView scores_f32,
    LamqPtrView out_ids_u32
) {
    if (!eng || !eng->ctx || !eng->p_qsa_topk || T == 0u || T > 16u || keep == 0u ||
        keep > n_groups || scores_f32.nbytes < (size_t)T * n_groups * 4u ||
        out_ids_u32.nbytes < (size_t)T * keep * 4u) return -1;
    @autoreleasepool {
        auto bs = eng->ctx->wrap_fresh(scores_f32);
        auto bo = eng->ctx->wrap_fresh(out_ids_u32);
        if (!bs.buf || !bo.buf) return -2;
        auto sb = eng->ctx->ensure_scratch(eng->scr.total_bytes);
        if (!sb) return -2;
        LamqMtl4Pass pass;
        if (!pass.begin(eng->ctx)) return -3;
        eng->encode_qsa_topk(pass, T, n_groups, keep, bs, bo, sb);
        return (pass.commit_and_wait() == 0) ? 0 : -3;
    }
}

void q4_engine_unbind_mtp(Q4NativeEngine *eng) {
    if (!eng || !eng->ctx) return;
    eng->release_drafter_bufs(eng->mtp_res_bufs);
    eng->mtp = Q4BoundMTP{};
}

int q4_engine_bind_mtp(Q4NativeEngine *eng, const Q4MTPDesc *desc) {
    if (!eng || !eng->ctx || !eng->model_bound || !desc) return -1;
    @autoreleasepool {
        q4_engine_unbind_mtp(eng);
        auto &bm = eng->mtp;
        auto *reg = &eng->mtp_res_bufs;
        bm.norm_emb = eng->wrap_opt(desc->norm_emb, true, reg);
        bm.norm_hid = eng->wrap_opt(desc->norm_hid, true, reg);
        bm.fc_emb = eng->bind_linear(desc->fc_emb, true, reg);
        bm.fc_hid = eng->bind_linear(desc->fc_hid, true, reg);
        bm.final_mixer = eng->bind_hc(desc->final_mixer, true, reg);
        if (desc->kv_idx_lin.kind != 0u) {
            bm.kv_idx_lin = eng->bind_linear(desc->kv_idx_lin, true, reg);
        }

        const auto &ld = desc->layer;
        auto &bl = bm.layer;
        bl.layer_idx = 0;
        bl.is_full_attn = 1;
        bl.has_ple = 0;
        bl.attn_hc = eng->bind_hc(ld.attn_hc, true, reg);
        bl.mlp_hc = eng->bind_hc(ld.mlp_hc, true, reg);
        bl.qsa_q_proj = eng->bind_linear(ld.qsa_q_proj, true, reg);
        bl.qsa_o_proj = eng->bind_linear(ld.qsa_o_proj, true, reg);
        bl.qsa_kv_idx_w = eng->wrap_opt(ld.qsa_kv_idx_w, true, reg);
        bl.qsa_q_norm = eng->wrap_opt(ld.qsa_q_norm, true, reg);
        bl.qsa_k_norm = eng->wrap_opt(ld.qsa_k_norm, true, reg);
        bl.qsa_idx_q_norm = eng->wrap_opt(ld.qsa_idx_q_norm, true, reg);
        bl.qsa_idx_k_norm = eng->wrap_opt(ld.qsa_idx_k_norm, true, reg);
        bl.sh_gu = eng->bind_linear(ld.sh_gu, true, reg);
        bl.sh_dn = eng->bind_linear(ld.sh_dn, true, reg);
        bl.sh_gate_w = eng->wrap_opt(ld.sh_gate_w, true, reg);
        bl.router_w = eng->wrap_opt(ld.router_w, true, reg);
        bl.router_w_bf16 = ld.router_w_bf16;
        bl.gu_s_in = eng->wrap_opt(ld.gu_s_in, true, reg);
        bl.dn_s_in_all = eng->wrap_opt(ld.dn_s_in_all, true, reg);
        if (!eng->bind_moe_side(ld.gu_side, bl.gu_side, true, reg)) return -2;
        if (!eng->bind_moe_side(ld.dn_side, bl.dn_side, true, reg)) return -3;

        bm.draft_stage_mats = desc->draft_stage_mats;
        bm.draft_stage_rows = desc->draft_stage_rows;
        bm.draft_tail_mats = desc->draft_tail_mats;
        bm.draft_tail_rows = desc->draft_tail_rows;
        if (bm.draft_stage_mats > 0u) {
            for (int i = 0; i < 8; ++i) {
                if (desc->draft_stage_kname[i] && desc->draft_stage_kname[i][0]) {
                    bm.draft_stage_sg[i] = desc->draft_stage_sg[i];
                    bm.draft_stage_ntg[i] = desc->draft_stage_ntg[i];
                    bm.draft_stage_pso[i] = eng->ctx->pso(desc->draft_stage_kname[i]);
                } else {
                    bm.draft_stage_sg[i] = eng->lm_head.stage_sg[i];
                    bm.draft_stage_ntg[i] = eng->lm_head.stage_ntg[i];
                    bm.draft_stage_pso[i] = eng->lm_head.stage_pso[i];
                }
                if (!bm.draft_stage_pso[i]) return -4;
            }
        }
        if (!bm.norm_emb.buf || !bm.norm_hid.buf || !bl.qsa_kv_idx_w.buf) return -5;
        bm.bound = true;
        return 0;
    }
}

int q4_engine_set_mtp_prompt_tail_cands(
    Q4NativeEngine *eng,
    const uint32_t *cands_xy,
    uint32_t n_cands
) {
    if (!eng || !eng->model_bound) return -1;
    if (!eng->io_buf) return -2;
    if (n_cands == 0u || !cands_xy) {
        eng->mtp_prompt_cands_n = 0u;
        return 0;
    }
    const uint32_t max_in = std::min<uint32_t>(n_cands, 2048u);
    uint32_t *dst = (uint32_t *)((uint8_t *)[eng->io_buf contents] + eng->io_mtp_prompt_cands_off);
    const uint32_t tail_m = eng->lm_head.tail_m;
    const uint32_t tail_nm = eng->lm_head.tail_n_mats;
    const uint32_t min_mi = eng->mtp_tail_buckets < 0
        ? eng->mtp.draft_tail_mats : (uint32_t)eng->mtp_tail_buckets;
    uint32_t out_n = 0u;
    for (uint32_t i = 0u; i < max_in; ++i) {
        const uint32_t row = cands_xy[2u * i + 0u];
        const uint32_t word = cands_xy[2u * i + 1u];
        const uint32_t mi = word >> 16u;
        if (row >= tail_m || mi >= tail_nm) continue;
        if (mi < min_mi) continue;
        dst[2u * out_n + 0u] = row;
        dst[2u * out_n + 1u] = (word & 0xFFFF0000u) | 1u;
        ++out_n;
    }
    eng->mtp_prompt_cands_n = out_n;
    return 0;
}

void *q4_engine_mtp_mixed_ptr(Q4NativeEngine *eng) { return q4_engine_io_final_ptr(eng); }
void *q4_engine_mtp_h_ptr(Q4NativeEngine *eng) { return q4_engine_io_wide_ptr(eng); }
void *q4_engine_mtp_logits_ptr(Q4NativeEngine *eng) { return q4_engine_io_logits_ptr(eng); }

static void q4_encode_mtp_prefix_and_kv(
    Q4NativeEngine *eng,
    LamqMtl4Pass &pass,
    id<MTLBuffer> sb,
    const LamqBufRef &b_tok,
    const LamqBufRef &b_hw,
    const LamqBufRef &b_cos,
    const LamqBufRef &b_sin,
    const LamqBufRef &c_kc,
    const LamqBufRef &c_ks,
    const LamqBufRef &c_kb,
    const LamqBufRef &c_vc,
    const LamqBufRef &c_vs,
    const LamqBufRef &c_vb,
    const LamqBufRef &c_qr,
    const LamqBufRef &c_qc,
    const Q4MTPCacheDesc *cache,
    int kv_idx_mode,
    uint32_t T,
    uint32_t start_pos,
    uint32_t rope_off,
    uint32_t rope_start,
    bool cache_only,
    uint32_t gpu_tok_mode,
    const int32_t *token_ids,
    bool last_only_q = false,
    bool is_tree = false,
    uint32_t depths_lo = 0u,
    uint32_t depths_hi = 0u
) {
    const auto &bm = eng->mtp;
    const auto &bl = bm.layer;
    auto barrier = [&]() { pass.barrier(); };
    const uint32_t q_T = last_only_q ? 1u : T;
    const uint32_t q_idx = last_only_q ? (T - 1u) : 0u;
    const uint32_t q_rope_start = rope_start + q_idx;

    {
        Q4Dims cfg{T, gpu_tok_mode, (uint32_t)eng->has_gpu_rows, 0u};
        pass.set_pso(eng->p_mtp_pre_norm);
        pass.set_buf(0, b_tok);
        pass.set_buf(1, b_hw);
        pass.set_buf(2, bm.norm_emb);
        pass.set_buf(3, bm.norm_hid);
        pass.set_buf(4, sb, eng->scr.mtp_en);
        pass.set_buf(5, sb, eng->scr.mtp_hn);
        pass.set_buf(6, eng->has_gpu_embed ? eng->embed_dense.buf : sb,
                     eng->has_gpu_embed ? eng->embed_dense.offset : 0);
        pass.set_buf(7, eng->embed_rows.buf ? eng->embed_rows.buf : sb,
                     eng->embed_rows.buf ? eng->embed_rows.offset : 0);
        pass.set_bytes(8, token_ids, 16u * sizeof(int32_t));
        pass.set_bytes(9, &cfg, sizeof(cfg));
        eng->dispatch_tgs(pass, MTLSizeMake(T * 5u, 1, 1), MTLSizeMake(256, 1, 1));
        barrier();
    }

    eng->encode_linear(pass, bm.fc_emb, T, sb, eng->scr.mtp_en, sb, eng->scr.mtp_pe);
    // All four streams use the same 2048-wide projection. Pack partial
    // affine tiles across streams during fused KV updates. Preserve the
    // wide NAX dispatch and explicitly selected small-tile thresholds.
    const bool pack = T <= 6u && eng->nax8_min_T > 8u && eng->nax8_q5_min_T > 8u &&
                      eng->nax8_q6_min_T > 8u;
    const uint32_t tile = (pack || T <= 2u) ? 8u : T;
    for (uint32_t row = 0; row < 4u * T; row += tile) {
        const NSUInteger off = (NSUInteger)row * 2048u * 2u;
        const uint32_t count = std::min(tile, 4u * T - row);
        eng->encode_linear(pass, bm.fc_hid, count, sb, eng->scr.mtp_hn + off, sb, eng->scr.mtp_ph + off);
    }
    barrier();

    {
        Q4Dims cfg{T, 0u, 0u, 0u};
        pass.set_pso(eng->p_mtp_fc_add_norm);
        pass.set_buf(0, sb, eng->scr.mtp_pe);
        pass.set_buf(1, sb, eng->scr.mtp_ph);
        pass.set_buf(2, bl.attn_hc.hc_norm);
        pass.set_buf(3, sb, eng->scr.h_a);
        pass.set_buf(4, sb, eng->scr.h_norm);
        pass.set_bytes(5, &cfg, sizeof(cfg));
        eng->dispatch_tgs(pass, MTLSizeMake(T * 4u, 1, 1), MTLSizeMake(256, 1, 1));
        barrier();
    }

    eng->encode_hc(pass, bl.attn_hc, T, sb, eng->scr.h_norm, eng->scr.h_in, eng->scr.hc_inj);
    barrier();

    if (!cache_only) {
        eng->encode_linear(pass, bl.qsa_q_proj, q_T, sb, eng->scr.h_in + (NSUInteger)q_idx * 2048u * 2u, sb, eng->scr.q_raw);
    }
    if (bm.kv_idx_lin.kind != 0u) {
        eng->encode_linear(pass, bm.kv_idx_lin, T, sb, eng->scr.h_in, sb, eng->scr.kv_idx);
    } else {
        eng->encode_bf16_raw(pass, bl.qsa_kv_idx_w, T, 1664u, 2048u, sb, eng->scr.h_in, sb, eng->scr.kv_idx);
    }
    barrier();

    if (!cache_only) {
        uint32_t q_meta[5] = {q_T, q_rope_start, is_tree ? depths_lo : 0u, is_tree ? depths_hi : 0u, is_tree ? 1u : 0u};
        pass.set_pso(eng->p_qsa_prep_q);
        pass.set_buf(0, sb, eng->scr.q_raw);
        pass.set_buf(1, bl.qsa_q_norm);
        pass.set_buf(2, b_cos);
        pass.set_buf(3, b_sin);
        pass.set_buf(4, sb, eng->scr.q_rot);
        pass.set_buf(5, sb, eng->scr.gate);
        pass.set_bytes(6, q_meta, sizeof(q_meta));
        eng->dispatch_tgs(pass, MTLSizeMake(q_T * 16u, 1, 1), MTLSizeMake(256, 1, 1));
    }
    {
        uint32_t kv_meta[7] = {T, start_pos, rope_start, cache->cap, is_tree ? depths_lo : 0u, is_tree ? depths_hi : 0u, is_tree ? 1u : 0u};
        pass.set_pso(eng->p_qsa_kv_store[kv_idx_mode]);
        pass.set_buf(0, sb, eng->scr.kv_idx);
        pass.set_buf(1, bl.qsa_k_norm);
        pass.set_buf(2, b_cos);
        pass.set_buf(3, b_sin);
        pass.set_buf(4, c_kc);
        pass.set_buf(5, c_ks);
        pass.set_buf(6, c_kb);
        pass.set_buf(7, c_vc);
        pass.set_buf(8, c_vs);
        pass.set_buf(9, c_vb);
        pass.set_bytes(10, kv_meta, sizeof(kv_meta));
        eng->dispatch_tgs(pass, MTLSizeMake(T * 2u, 1, 1), MTLSizeMake(256, 1, 1));
    }
    if (!cache_only) {
        uint32_t iq_meta[5] = {q_T, q_rope_start, is_tree ? depths_lo : 0u, is_tree ? depths_hi : 0u, is_tree ? 1u : 0u};
        pass.set_pso(eng->p_qsa_prep_iq);
        pass.set_buf(0, sb, eng->scr.kv_idx + (NSUInteger)q_idx * 1664u * 2u);
        pass.set_buf(1, bl.qsa_idx_q_norm);
        pass.set_buf(2, b_cos);
        pass.set_buf(3, b_sin);
        pass.set_buf(4, sb, eng->scr.iq_rot);
        pass.set_bytes(5, iq_meta, sizeof(iq_meta));
        eng->dispatch_tgs(pass, MTLSizeMake(q_T * 4u, 1, 1), MTLSizeMake(128, 1, 1));
    }
    if (!is_tree) {
        uint32_t meta[6] = {T, start_pos, cache->raw_ring, 0u, rope_off, cache->raw_width ? cache->raw_width : 256u};
        eng->qsa_keys.back().invalidate(start_pos);
        pass.set_pso(eng->p_qsa_update_ik);
        pass.set_buf(0, sb, eng->scr.kv_idx);
        pass.set_buf(1, bl.qsa_idx_k_norm);
        pass.set_buf(2, b_cos);
        pass.set_buf(3, b_sin);
        pass.set_buf(4, c_qr);
        pass.set_buf(5, c_qc);
        pass.set_buf(6, sb, 0);
        pass.set_buf(7, sb, 0);
        pass.set_bytes(8, meta, sizeof(meta));
        eng->dispatch_tgs(pass, MTLSizeMake(1, 1, 1), MTLSizeMake(128, 1, 1));
    }
}

static int q4_mtp_forward_impl(
    Q4NativeEngine *eng,
    const Q4CacheDesc *target_cache,
    const Q4MTPCacheDesc *cache,
    const Q4MTPSyncArgs *sync_args,
    Q4MTPArgs *args
) {
    if (!eng || !eng->mtp.bound || !cache || !args) return -1;
    const uint32_t upd_T = sync_args ? sync_args->upd_T : 0u;
    const uint32_t T = args->T;
    const uint32_t T_pre = upd_T + T;
    const bool is_tree = (args->tree_mode != 0u);
    if (T == 0u || T_pre > 16u) return -2;
    if (upd_T > 0u && (T != 1u || is_tree)) return -2;
    if (is_tree && (args->tree_total_nodes == 0u || args->tree_total_nodes > 16u)) return -2;
    const int kv_idx_mode = (cache->kv_bits == 0u) ? 0 : (cache->kv_bits == 8u ? 1 : (cache->kv_bits == 4u ? 2 : -1));
    if (kv_idx_mode < 0) return -3;

    @autoreleasepool {
        const auto &bm = eng->mtp;
        const auto &bl = bm.layer;
        const uint32_t pre_start_pos = (sync_args && upd_T > 0u) ? sync_args->mtp_start_pos : args->start_pos;
        const uint32_t start_pos = pre_start_pos + upd_T;
        const uint32_t end_pos = start_pos + T;
        const uint32_t tree_base = is_tree ? args->tree_base_pos : start_pos;
        const uint32_t tree_total = is_tree ? args->tree_total_nodes : 0u;
        const uint32_t rope_off = (uint32_t)(1 + args->rope_delta);
        const uint32_t pre_rope_start = (is_tree ? tree_base : pre_start_pos) + rope_off;
        uint32_t max_depth = T - 1u;
        if (is_tree) {
            max_depth = 0u;
            for (uint32_t t = 0u; t < T; ++t) {
                const uint32_t d = (args->tree_depths_packed[t >> 3u] >> ((t & 7u) * 4u)) & 15u;
                if (d > max_depth) max_depth = d;
            }
        }
        const uint32_t n_groups = is_tree ? (tree_base / eng->indexer_gs) : (end_pos / eng->indexer_gs);
        if (n_groups > eng->scr.max_groups_cap) {
            const uint32_t new_g = std::max<uint32_t>(n_groups, eng->scr.max_groups_cap * 2u);
            eng->scr.build(new_g, eng->lm_head.m0, eng->lm_head.m1, eng->lm_head.n_mats, eng->lm_head.tail_n_mats);
        }
        id<MTLBuffer> sb = eng->ctx->ensure_scratch(eng->scr.total_bytes);
        if (!sb) return -4;
        id<MTLBuffer> iob = eng->io_buf;
        uint8_t *io_base = (uint8_t *)[iob contents];

        auto b_cos = eng->ctx->wrap(cache->cos_table, true);
        auto b_sin = eng->ctx->wrap(cache->sin_table, true);

        const bool use_gpu_tok = (args->use_gpu_tok != 0u && eng->has_gpu_embed != 0);
        int32_t all_tok_ids[16] = {0};
        for (uint32_t t = 0u; t < upd_T; ++t) all_tok_ids[t] = sync_args->upd_token_ids[t];
        for (uint32_t t = 0u; t < T; ++t) all_tok_ids[upd_T + t] = args->token_ids[t];

        LamqBufRef b_tok{iob, (NSUInteger)eng->io_ple_off, (NSUInteger)(T_pre * 2048u * 2u)};
        if (!use_gpu_tok) {
            if (upd_T > 0u) {
                if (!sync_args->upd_tok_emb_cpu) return -5;
                std::memcpy(io_base + eng->io_ple_off, sync_args->upd_tok_emb_cpu, (size_t)upd_T * 2048u * 2u);
            }
            const void *src = args->tok_emb_cpu ? args->tok_emb_cpu : (const void *)(uintptr_t)args->tok_emb.ptr;
            if (!src) return -5;
            std::memcpy(io_base + eng->io_ple_off + (size_t)upd_T * 2048u * 2u, src, (size_t)T * 2048u * 2u);
        }
        LamqBufRef b_hw{iob, (NSUInteger)eng->io_aux_off, (NSUInteger)(T_pre * 8192u * 2u)};
        if (upd_T > 0u) {
            const uint8_t *wide_src = io_base + eng->io_wide_off;
            uint8_t *dst = io_base + eng->io_aux_off;
            if (sync_args->upd_h_from_io != 0u) {
                for (uint32_t t = 0u; t < upd_T; ++t) {
                    if (t == 0u && sync_args->upd_has_prev_h != 0u) {
                        if (!sync_args->upd_prev_h_cpu) return -5;
                        std::memcpy(dst, sync_args->upd_prev_h_cpu, 8192u * 2u);
                    } else {
                        std::memcpy(dst + (size_t)t * 8192u * 2u, wide_src + (size_t)sync_args->upd_h_rows[t] * 8192u * 2u, 8192u * 2u);
                    }
                }
            } else {
                if (!sync_args->upd_h_wide.ptr) return -5;
                std::memcpy(dst, (const void *)(uintptr_t)sync_args->upd_h_wide.ptr, (size_t)upd_T * 8192u * 2u);
            }
            if (args->use_io_h_wide != 0u) {
                std::memcpy(dst + (size_t)upd_T * 8192u * 2u, wide_src + (size_t)args->h_wide_row_off * 8192u * 2u, 8192u * 2u);
            } else {
                if (!args->h_wide.ptr) return -5;
                std::memcpy(dst + (size_t)upd_T * 8192u * 2u, (const void *)(uintptr_t)args->h_wide.ptr, 8192u * 2u);
            }
        } else if (args->use_io_h_wide != 0u) {
            b_hw = {iob, (NSUInteger)(eng->io_wide_off + (size_t)args->h_wide_row_off * 8192u * 2u), (NSUInteger)(T * 8192u * 2u)};
        } else {
            if (!args->h_wide.ptr) return -5;
            std::memcpy(io_base + eng->io_aux_off, (const void *)(uintptr_t)args->h_wide.ptr, (size_t)T * 8192u * 2u);
        }
        auto c_kc  = eng->ctx->wrap(cache->k_cache, true);
        auto c_vc  = eng->ctx->wrap(cache->v_cache, true);
        auto c_qr  = eng->ctx->wrap(cache->qsa_k_raw, true);
        auto c_qc  = eng->ctx->wrap(cache->qsa_k_cmp, true);
        if (!b_cos.buf || !b_sin.buf || !b_tok.buf || !b_hw.buf || !c_kc.buf || !c_vc.buf || !c_qr.buf || !c_qc.buf) return -5;
        LamqBufRef c_ks{sb, 0, 0}, c_kb{sb, 0, 0}, c_vs{sb, 0, 0}, c_vb{sb, 0, 0};
        if (cache->kv_bits != 0u) {
            c_ks = eng->ctx->wrap(cache->k_scale, true);
            c_kb = eng->ctx->wrap(cache->k_bias, true);
            c_vs = eng->ctx->wrap(cache->v_scale, true);
            c_vb = eng->ctx->wrap(cache->v_bias, true);
            if (!c_ks.buf || !c_kb.buf || !c_vs.buf || !c_vb.buf) return -6;
        }

        LamqMtl4Pass pass;
        if (!pass.begin(eng->ctx, !eng->use_serial)) return -7;
        auto barrier = [&]() { pass.barrier(); };
        Q4ForwardTimer timer;
        timer.begin(pass, eng->forward_heap, args->profile);

        // Concurrent target cache rollback / commit_tree (100% disjoint buffers -> zero barrier needed!)
        if (sync_args && sync_args->target_sync_mode == 1u) {
            int rc_t = q4_encode_rollback(
                eng, pass, target_cache, sync_args->target_n_keep, sync_args->target_start_pos,
                sync_args->gdn_write_off, sync_args->defer_gdn != 0u
            );
            if (rc_t != 0) { pass.commit_and_wait(); return rc_t; }
        } else if (sync_args && sync_args->target_sync_mode == 2u) {
            int rc_t = q4_encode_commit_tree(
                eng, pass, target_cache, sync_args->target_path, sync_args->target_n_keep,
                sync_args->target_start_pos, sync_args->target_is_linear_prefix,
                sync_args->gdn_write_off, sync_args->defer_gdn != 0u
            );
            if (rc_t != 0) { pass.commit_and_wait(); return rc_t; }
        }

        q4_encode_mtp_prefix_and_kv(
            eng, pass, sb, b_tok, b_hw, b_cos, b_sin,
            c_kc, c_ks, c_kb, c_vc, c_vs, c_vb, c_qr, c_qc,
            cache, kv_idx_mode, T_pre, pre_start_pos, rope_off, pre_rope_start,
            args->cache_only != 0u, use_gpu_tok ? 1u : 0u, all_tok_ids, (upd_T > 0u),
            is_tree, args->tree_depths_packed[0], args->tree_depths_packed[1]
        );
        NSUInteger h_cur_off = eng->scr.h_a + (NSUInteger)upd_T * 8192u * 2u;
        NSUInteger h_nxt_off = eng->scr.h_b;
        const NSUInteger attn_inj_off = eng->scr.hc_inj + (NSUInteger)upd_T * 4u * 2u;

        bool mtp_used_cert_sample = false;
        bool mtp_is_draft = false;
        uint32_t mtp_pre_rows = 0u, mtp_t_mats = 0u, mtp_t_rows = 0u, mtp_out_v = 0u;
        if (!args->cache_only) {
            barrier();
            timer.mark(pass, "prefix_kv_sync");
            const uint32_t max_end = is_tree ? (tree_base + max_depth + 1u) : end_pos;
            const bool is_sparse = (max_end > eng->indexer_budget) && (n_groups > 0u);
            const uint32_t keep = std::min<uint32_t>(eng->indexer_budget / eng->indexer_gs, n_groups);
            if (is_sparse) {
                eng->encode_qsa_index(pass, sb, c_qc, {T, is_tree ? tree_base : start_pos, n_groups, is_tree ? 1u : 0u},
                                      keep, &eng->qsa_keys.back());
            }
            timer.mark(pass, "qsa_index");
            id<MTLComputePipelineState> sgm_st = is_sparse
                ? eng->p_qsa_sparse_sdpa_sgm[kv_idx_mode]
                : eng->p_qsa_dense_sdpa_sgm[kv_idx_mode];
            const bool use_sgm = (sgm_st != nil);
            const bool use_dense_m = (!use_sgm && !is_sparse && T >= 2u && eng->p_qsa_dense_sdpa_m[kv_idx_mode][0] != nil);
            const uint32_t sdpa_tb = (T <= 4u) ? T : ((T <= 6u) ? 3u : 4u);
            const uint32_t sdpa_ng = use_dense_m ? ((T + sdpa_tb - 1u) / sdpa_tb) : T;
            const uint32_t N_SPLITS = use_sgm
                ? ((T <= 2u) ? 12u : 6u)
                : (use_dense_m ? ((sdpa_ng == 1u) ? 16u : 12u) : ((T <= 2u) ? 12u : 8u));
            uint32_t meta[14] = {
                T, is_tree ? tree_base : start_pos, cache->cap, N_SPLITS, keep,
                0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
                is_tree ? tree_total : 0u
            };
            if (is_tree) {
                for (uint32_t k = 0u; k < 8u; ++k) meta[5u + k] = args->tree_anc[k];
            }
            id<MTLComputePipelineState> sdpa_st = use_sgm
                ? sgm_st
                : (is_sparse
                    ? eng->p_qsa_sparse_sdpa[kv_idx_mode]
                    : (use_dense_m ? eng->p_qsa_dense_sdpa_m[kv_idx_mode][sdpa_tb - 2u]
                                   : eng->p_qsa_dense_sdpa[kv_idx_mode]));
            pass.set_pso(sdpa_st);
            pass.set_buf(0, sb, eng->scr.q_rot);
            pass.set_buf(1, c_kc);
            pass.set_buf(2, c_ks);
            pass.set_buf(3, c_kb);
            pass.set_buf(4, c_vc);
            pass.set_buf(5, c_vs);
            pass.set_buf(6, c_vb);
            pass.set_buf(7, sb, eng->scr.group_ids);
            pass.set_buf(8, sb, eng->scr.o_part);
            pass.set_buf(9, sb, eng->scr.lse_part);
            pass.set_bytes(10, meta, sizeof(meta));
            pass.dispatch_tgs(MTLSizeMake(1, sdpa_ng * 2u, N_SPLITS), MTLSizeMake(use_sgm ? 128u : 256u, 1, 1));
            barrier();
            {
                Q4Dims cfg{T, N_SPLITS, 0u, 0u};
                pass.set_pso(eng->p_qsa_merge_gate);
                pass.set_buf(0, sb, eng->scr.o_part);
                pass.set_buf(1, sb, eng->scr.lse_part);
                pass.set_buf(2, sb, eng->scr.gate);
                pass.set_buf(3, sb, eng->scr.attn_gated);
                pass.set_bytes(4, &cfg, sizeof(cfg));
                pass.dispatch_tgs(MTLSizeMake(T * 16u, 1, 1), MTLSizeMake(256, 1, 1));
                barrier();
            }
            timer.mark(pass, "qsa_sdpa");
            eng->encode_linear(pass, bl.qsa_o_proj, T, sb, eng->scr.attn_gated, sb, eng->scr.a_out);
            barrier();

            {
                Q4Dims cfg{T, 1u, 0u, 0u};
                pass.set_pso(eng->p_hc_combine_norm);
                pass.set_buf(0, sb, h_cur_off);
                pass.set_buf(1, sb, eng->scr.a_out);
                pass.set_buf(2, sb, attn_inj_off);
                pass.set_buf(3, bl.mlp_hc.hc_norm);
                pass.set_buf(4, sb, h_nxt_off);
                pass.set_buf(5, sb, eng->scr.h_norm);
                pass.set_bytes(6, &cfg, sizeof(cfg));
                pass.dispatch_tgs(MTLSizeMake(T * 4u, 1, 1), MTLSizeMake(256, 1, 1));
                barrier();
                h_cur_off = h_nxt_off;
                h_nxt_off = eng->scr.h_a;
            }

            eng->encode_hc(pass, bl.mlp_hc, T, sb, eng->scr.h_norm, eng->scr.h_in, eng->scr.hc_inj);
            barrier();

            timer.mark(pass, "qsa_out_hc");
            eng->encode_linear(pass, bl.sh_gu, T, sb, eng->scr.h_in, sb, eng->scr.sh_gu);
            eng->encode_bf16_raw(pass, bl.sh_gate_w, T, 1u, 2048u, sb, eng->scr.h_in, sb, eng->scr.sh_gate);
            eng->encode_router(pass, bl.router_w, bl.router_w_bf16 != 0, T, sb, eng->scr.h_in, sb, eng->scr.r_logits);
            {
                pass.set_pso(eng->p_rht2048);
                pass.set_buf(0, sb, eng->scr.h_in);
                pass.set_buf(1, bl.gu_s_in);
                pass.set_buf(2, sb, eng->scr.xr_gu);
                pass.dispatch_tgs(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
            }
            barrier();

            {
                Q4Dims cfg{T, 0u, 0u, 0u};
                pass.set_pso(eng->p_sh_swiglu);
                pass.set_buf(0, sb, eng->scr.sh_gu);
                pass.set_buf(1, sb, eng->scr.sh_mid);
                pass.set_bytes(2, &cfg, sizeof(cfg));
                pass.dispatch_tgs(MTLSizeMake(T * 2u, 1, 1), MTLSizeMake(256, 1, 1));
            }
            const bool both_f456 = (bl.gu_side.f456_mask != 0u && bl.dn_side.f456_mask != 0u);
            timer.mark(pass, "shared_router_rht");
            if (both_f456) {
                Q4Dims pcfg{T, bl.gu_side.f456_mask, bl.dn_side.f456_mask, 0u};
                pass.set_pso(eng->p_router_top8_plan_f456);
                pass.set_buf(0, sb, eng->scr.r_logits);
                pass.set_buf(1, bl.gu_side.exp_fid);
                pass.set_buf(2, bl.dn_side.exp_fid);
                pass.set_buf(3, sb, eng->scr.r_eids);
                pass.set_buf(4, sb, eng->scr.r_topw);
                pass.set_buf(5, sb, eng->scr.moe_f456_plan);
                pass.set_bytes(6, &pcfg, sizeof(pcfg));
                const bool direct_r3 = pcfg.a == 1u && pcfg.b == 2u && pcfg.c == 2u;
                pass.dispatch_tgs(MTLSizeMake(1, 1, 1), MTLSizeMake(direct_r3 ? 32u : 256u, 1, 1));
                barrier();

                eng->encode_linear(pass, bl.sh_dn, T, sb, eng->scr.sh_mid, sb, eng->scr.sh_dn);
                eng->encode_moe_f456(pass, bl.gu_side, T, true, sb, eng->scr.xr_gu, eng->scr.gu_out);
                barrier();
            } else {
                {
                    pass.set_pso(eng->p_router_top8);
                    pass.set_buf(0, sb, eng->scr.r_logits);
                    pass.set_buf(1, sb, eng->scr.r_eids);
                    pass.set_buf(2, sb, eng->scr.r_topw);
                    pass.dispatch_tgs(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
                }
                barrier();

                eng->encode_linear(pass, bl.sh_dn, T, sb, eng->scr.sh_mid, sb, eng->scr.sh_dn);
                const bool any_f456 = (bl.gu_side.f456_mask != 0u || bl.dn_side.f456_mask != 0u);
                const bool need_legacy_plan = (T > 1u);
                if (any_f456) {
                    Q4Dims pcfg{T * 8u, bl.gu_side.f456_mask, bl.dn_side.f456_mask, 0u};
                    pass.set_pso(eng->p_moe_plan_f456);
                    pass.set_buf(0, sb, eng->scr.r_eids);
                    pass.set_buf(1, bl.gu_side.exp_fid);
                    pass.set_buf(2, bl.dn_side.exp_fid);
                    pass.set_buf(3, sb, eng->scr.moe_f456_plan);
                    pass.set_bytes(4, &pcfg, sizeof(pcfg));
                    pass.dispatch_tgs(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
                }
                const uint32_t leg_plan_cap_mtp = (bl.gu_side.pso_plan != nil) ? bl.gu_side.plan_cap : bl.dn_side.plan_cap;
                if (need_legacy_plan) {
                    const auto &leg_side = (bl.gu_side.pso_plan != nil) ? bl.gu_side : bl.dn_side;
                    uint32_t pmeta[1] = {T * 8u};
                    pass.set_pso(leg_side.pso_plan);
                    pass.set_buf(0, sb, eng->scr.r_eids);
                    pass.set_buf(1, leg_side.exp_fid);
                    pass.set_bytes(2, pmeta, sizeof(pmeta));
                    pass.set_buf(3, sb, eng->scr.moe_plan);
                    pass.dispatch_tgs(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
                }
                if (any_f456 || need_legacy_plan) barrier();
                if (bl.gu_side.f456_mask != 0u) {
                    eng->encode_moe_f456(pass, bl.gu_side, T, true, sb, eng->scr.xr_gu, eng->scr.gu_out);
                } else {
                    eng->encode_moe_side(
                        pass, bl.gu_side, T, 8u, sb, eng->scr.xr_gu,
                        (T == 1u) ? eng->scr.r_eids : eng->scr.moe_plan, eng->scr.gu_out,
                        leg_plan_cap_mtp
                    );
                }
                barrier();
            }

            timer.mark(pass, "moe_gu_shared_dn");
            {
                pass.set_pso(eng->p_swiglu_rht512);
                pass.set_buf(0, sb, eng->scr.gu_out);
                pass.set_buf(1, bl.dn_s_in_all);
                pass.set_buf(2, sb, eng->scr.r_eids);
                pass.set_buf(3, sb, eng->scr.xr_dn);
                pass.dispatch_tgs(MTLSizeMake(T * 8u, 1, 1), MTLSizeMake(256, 1, 1));
                barrier();
            }
            timer.mark(pass, "swiglu_rht");
            if (bl.dn_side.f456_mask != 0u) {
                eng->encode_moe_f456(pass, bl.dn_side, T, false, sb, eng->scr.xr_dn, eng->scr.dn_out);
            } else {
                const uint32_t leg_plan_cap_mtp_dn = (bl.gu_side.pso_plan != nil) ? bl.gu_side.plan_cap : bl.dn_side.plan_cap;
                eng->encode_moe_side(
                    pass, bl.dn_side, T, 1u, sb, eng->scr.xr_dn,
                    (T == 1u) ? eng->scr.r_eids : eng->scr.moe_plan, eng->scr.dn_out,
                    leg_plan_cap_mtp_dn
                );
            }
            barrier();

            timer.mark(pass, "moe_dn");
            // Fused MoE Reduce + Post-MLP HC Combine + final_mixer hc_norm!
            {
                Q4Dims cfg{T, 1u, 0u, 0u};
                pass.set_pso(eng->p_moe_reduce_hc_combine_norm);
                pass.set_buf(0, sb, eng->scr.dn_out);
                pass.set_buf(1, sb, eng->scr.r_topw);
                pass.set_buf(2, sb, eng->scr.sh_dn);
                pass.set_buf(3, sb, eng->scr.sh_gate);
                pass.set_buf(4, sb, h_cur_off);
                pass.set_buf(5, sb, eng->scr.hc_inj);
                pass.set_buf(6, bm.final_mixer.hc_norm);
                pass.set_buf(7, sb, h_nxt_off);
                pass.set_buf(8, sb, eng->scr.h_norm);
                pass.set_bytes(9, &cfg, sizeof(cfg));
                pass.dispatch_tgs(MTLSizeMake(T * 4u, 1, 1), MTLSizeMake(256, 1, 1));
                barrier();
                std::swap(h_cur_off, h_nxt_off);
            }

            {
                Q4Dims cfg{T, 8192u, 8192u, 0u};
                pass.set_pso(eng->p_copy_strided);
                pass.set_buf(0, sb, h_cur_off);
                pass.set_buf(1, iob, eng->io_wide_off);
                pass.set_bytes(2, &cfg, sizeof(cfg));
                pass.dispatch_tgs(MTLSizeMake(32, T, 1), MTLSizeMake(256, 1, 1));
            }
            eng->encode_hc(pass, bm.final_mixer, T, sb, eng->scr.h_norm, eng->scr.h_final, eng->scr.hc_inj);
            barrier();

            timer.mark(pass, "reduce_final_hc");
            if (args->logits_mode == 0u) {
                Q4Dims cfg{T, 2048u, 2048u, 0u};
                pass.set_pso(eng->p_copy_strided);
                pass.set_buf(0, sb, eng->scr.h_final);
                pass.set_buf(1, iob, eng->io_final_off);
                pass.set_bytes(2, &cfg, sizeof(cfg));
                pass.dispatch_tgs(MTLSizeMake(8, T, 1), MTLSizeMake(256, 1, 1));
            } else {
                const auto &bh = eng->lm_head;
                const bool has_cert = (bh.tail_n_mats > 0u);
                const bool is_draft = (args->logits_mode == 2u && (bm.draft_stage_mats > 0u || bm.draft_tail_mats > 0u));
                const uint32_t st_mats = is_draft ? bm.draft_stage_mats : bh.n_mats;
                const uint32_t st_rows = is_draft ? bm.draft_stage_rows : bh.m1;
                const uint32_t t_mats = has_cert ? ((is_draft && eng->mtp_pre_only) ? 0u : (is_draft ? bm.draft_tail_mats : bh.tail_n_mats)) : 0u;
                const uint32_t t_rows = has_cert ? ((is_draft && eng->mtp_pre_only) ? 0u : (is_draft ? bm.draft_tail_rows : bh.tail_m)) : 0u;
                const uint32_t out_v = is_draft ? (bh.m0 + st_rows + t_rows) : bh.vocab_size;
                const id<MTLComputePipelineState> *st_psos = is_draft ? bm.draft_stage_pso : bh.stage_pso;
                const uint32_t *st_sgs = is_draft ? bm.draft_stage_sg : bh.stage_sg;
                const uint32_t *st_ntgs = is_draft ? bm.draft_stage_ntg : bh.stage_ntg;

                mtp_is_draft = is_draft;
                mtp_pre_rows = st_rows;
                mtp_t_mats = t_mats;
                mtp_t_rows = t_rows;
                mtp_out_v = out_v;

                if (has_cert && args->sample_mode == 1u && args->sample_top_k >= 1u && args->sample_top_k <= 64u) {
                    mtp_used_cert_sample = true;
                    uint32_t c_mats = t_mats;
                    uint32_t c_rows = t_rows;
                    uint32_t p_n = 0u;
                    if (is_draft) eng->resolve_mtp_draft_tail(c_mats, c_rows, p_n);
                    std::memset(io_base + eng->io_cert_ovf_off, 0, 64u);
                    const float fcfg[4] = {args->sample_temp, args->sample_top_p, args->sample_min_p, 0.0f};
                    eng->encode_cert4p1_pruned(
                        pass, sb, iob, eng->scr.h_final, T,
                        st_mats, st_rows, st_psos, st_sgs, st_ntgs,
                        c_mats, c_rows,
                        args->sample_top_k, 2u, args->sample_write_q, 1u,
                        args->sample_u, fcfg,
                        iob, eng->io_topk_ids_off, iob, eng->io_topk_probs_off, false,
                        is_draft, 0u, 0u, p_n, args->profile ? &timer : nullptr
                    );
                } else if (has_cert) {
                    LamqBufRef b_lg{iob, (NSUInteger)eng->io_logits_off, (NSUInteger)((size_t)T * out_v * 4u)};
                    eng->encode_cert4p1_full(
                        pass, sb, b_lg, eng->scr.h_final, T,
                        st_mats, st_rows, st_psos, st_sgs, st_ntgs,
                        t_mats, t_rows, out_v, is_draft ? 0u : 1u
                    );
                    if (args->compute_top2 != 0u) {
                        barrier();
                        Q4Dims cfg{T, out_v, 0u, 0u};
                        pass.set_pso(eng->p_top2_prob);
                        pass.set_buf(0, iob, eng->io_logits_off);
                        pass.set_buf(1, iob, eng->io_amx_ids_off);
                        pass.set_buf(2, iob, eng->io_amx_vals_off);
                        pass.set_bytes(3, &cfg, sizeof(cfg));
                        pass.dispatch_tgs(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
                    }
                } else {
                    for (uint32_t t0 = 0u; t0 < T; t0 += 8u) {
                        const uint32_t tc = std::min<uint32_t>(8u, T - t0);
                        {
                            Q4Dims d{tc, bh.m0, 2048u, 0u};
                            pass.set_pso(bh.b0_is_bf16 ? eng->p_lm_bf16[tc - 1u] : eng->p_lm_fp16[tc - 1u]);
                            pass.set_buf(0, sb, eng->scr.h_final + (NSUInteger)t0 * 2048u * 2u);
                            pass.set_buf(1, bh.b0_dense);
                            pass.set_buf(2, sb, eng->scr.lm_y0 + (NSUInteger)t0 * bh.m0 * 4u);
                            pass.set_bytes(3, &d, sizeof(d));
                            pass.dispatch_tgs(MTLSizeMake((bh.m0 + 7u) / 8u, 1, 1), MTLSizeMake(128, 1, 1));
                        }
                        {
                            Q4Dims d{tc, 0u, 0u, 0u};
                            pass.set_pso(eng->p_rht2048_multi);
                            pass.set_buf(0, sb, eng->scr.h_final + (NSUInteger)t0 * 2048u * 2u);
                            pass.set_buf(1, bh.s_in);
                            pass.set_buf(2, sb, eng->scr.lm_xr);
                            pass.set_bytes(3, &d, sizeof(d));
                            pass.dispatch_tgs(MTLSizeMake(st_mats * tc, 1, 1), MTLSizeMake(256, 1, 1));
                        }
                        barrier();

                        {
                            const uint32_t sg = st_sgs[tc - 1u], ntg = st_ntgs[tc - 1u];
                            uint32_t meta[3] = {st_rows, st_mats, ntg};
                            pass.set_pso(st_psos[tc - 1u]);
                            pass.set_buf(0, sb, eng->scr.lm_xr);
                            pass.set_buf(1, bh.codes);
                            pass.set_buf(2, bh.scales);
                            pass.set_buf(3, bh.levels);
                            pass.set_buf(4, bh.dims);
                            for (int i = 0; i < 7; ++i) {
                                pass.set_buf((NSUInteger)(5 + i), bh.luts[i]);
                            }
                            pass.set_bytes(12, meta, sizeof(meta));
                            pass.set_buf(13, sb, eng->scr.lm_y1 + (NSUInteger)t0 * st_rows * 4u);
                            pass.dispatch_tgs(MTLSizeMake(ntg, 1, 1), MTLSizeMake(sg * 32u, 1, 1));
                            barrier();
                        }
                    }

                    if (is_draft) {
                        Q4Dims cfg{T, bh.m0, st_rows, 0u};
                        pass.set_pso(eng->p_concat_logits);
                        pass.set_buf(0, sb, eng->scr.lm_y0);
                        pass.set_buf(1, sb, eng->scr.lm_y1);
                        pass.set_buf(2, iob, eng->io_logits_off);
                        pass.set_bytes(3, &cfg, sizeof(cfg));
                        pass.dispatch_tgs(MTLSizeMake((out_v + 255u) / 256u, T, 1), MTLSizeMake(256, 1, 1));
                    } else {
                        Q4Dims cfg{T, bh.vocab_size, bh.m0, bh.m1};
                        pass.set_pso(eng->p_lm_scatter);
                        pass.set_buf(0, sb, eng->scr.lm_y0);
                        pass.set_buf(1, sb, eng->scr.lm_y1);
                        pass.set_buf(2, bh.inv_perm);
                        pass.set_buf(3, iob, eng->io_logits_off);
                        pass.set_bytes(4, &cfg, sizeof(cfg));
                        pass.dispatch_tgs(MTLSizeMake((bh.vocab_size + 255u) / 256u, T, 1), MTLSizeMake(256, 1, 1));
                    }
                    if (args->compute_top2 != 0u) {
                        barrier();
                        Q4Dims cfg{T, out_v, 0u, 0u};
                        pass.set_pso(eng->p_top2_prob);
                        pass.set_buf(0, iob, eng->io_logits_off);
                        pass.set_buf(1, iob, eng->io_amx_ids_off);
                        pass.set_buf(2, iob, eng->io_amx_vals_off);
                        pass.set_bytes(3, &cfg, sizeof(cfg));
                        pass.dispatch_tgs(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
                    }
                }
            }
        }

        timer.mark(pass, "cert_merge");
        int rc = pass.commit_and_wait();
        if (rc != 0) return -20;
        if (mtp_used_cert_sample) {
            const uint32_t *ovf = (const uint32_t *)(io_base + eng->io_cert_ovf_off);
            bool any_ovf = false;
            for (uint32_t t = 0u; t < T; ++t) if (ovf[t] != 0u) any_ovf = true;
            if (any_ovf) {
                const auto &bh = eng->lm_head;
                LamqBufRef b_lg{iob, (NSUInteger)eng->io_logits_off, (NSUInteger)((size_t)T * mtp_out_v * 4u)};
                LamqMtl4Pass fb;
                if (!fb.begin(eng->ctx, !eng->use_serial)) return -21;
                timer.mark(fb, "inter_cb_gap");
                if (mtp_t_mats > 0u && mtp_t_rows > 0u) {
                    if (T <= 8u) {
                        Q4Dims rd{T, 0u, 0u, 0u};
                        fb.set_pso(eng->p_rht2048_multi);
                        fb.set_buf(0, sb, eng->scr.h_final);
                        fb.set_buf(1, bh.tail_s_in);
                        fb.set_buf(2, sb, eng->scr.lm_xr_tail);
                        fb.set_bytes(3, &rd, sizeof(rd));
                        fb.dispatch_tgs(MTLSizeMake(mtp_t_mats * T, 1, 1), MTLSizeMake(256, 1, 1));
                        fb.barrier();
                        uint32_t fm[5] = {mtp_t_rows, mtp_t_mats, mtp_out_v, bh.m0 + mtp_pre_rows, mtp_is_draft ? 0u : 1u};
                        fb.set_pso(eng->p_cert_full[T - 1u]);
                        fb.set_buf(0, sb, eng->scr.lm_xr_tail);
                        fb.set_buf(1, bh.tail_hi4);
                        fb.set_buf(2, bh.tail_lo1);
                        fb.set_buf(3, bh.tail_scales);
                        fb.set_buf(4, bh.tail_lut32);
                        fb.set_buf(5, bh.tail_mat_ends);
                        fb.set_buf(6, bh.tail_to_vocab);
                        fb.set_buf(7, b_lg);
                        fb.set_bytes(8, fm, sizeof(fm));
                        fb.dispatch_tgs(MTLSizeMake((mtp_t_rows + 15u) / 16u, 1, 1), MTLSizeMake(256, 1, 1));
                    } else {
                        for (uint32_t t0 = 0u; t0 < T; t0 += 8u) {
                            const uint32_t tc = std::min<uint32_t>(8u, T - t0);
                            Q4Dims rd{tc, 0u, 0u, 0u};
                            fb.set_pso(eng->p_rht2048_multi);
                            fb.set_buf(0, sb, eng->scr.h_final + (NSUInteger)t0 * 2048u * 2u);
                            fb.set_buf(1, bh.tail_s_in);
                            fb.set_buf(2, sb, eng->scr.lm_xr_tail);
                            fb.set_bytes(3, &rd, sizeof(rd));
                            fb.dispatch_tgs(MTLSizeMake(mtp_t_mats * tc, 1, 1), MTLSizeMake(256, 1, 1));
                            fb.barrier();
                            uint32_t fm[5] = {mtp_t_rows, mtp_t_mats, mtp_out_v, bh.m0 + mtp_pre_rows, mtp_is_draft ? 0u : 1u};
                            fb.set_pso(eng->p_cert_full[tc - 1u]);
                            fb.set_buf(0, sb, eng->scr.lm_xr_tail);
                            fb.set_buf(1, bh.tail_hi4);
                            fb.set_buf(2, bh.tail_lo1);
                            fb.set_buf(3, bh.tail_scales);
                            fb.set_buf(4, bh.tail_lut32);
                            fb.set_buf(5, bh.tail_mat_ends);
                            fb.set_buf(6, bh.tail_to_vocab);
                            fb.set_buf(7, b_lg.buf, b_lg.offset + (NSUInteger)t0 * mtp_out_v * 4u);
                            fb.set_bytes(8, fm, sizeof(fm));
                            fb.dispatch_tgs(MTLSizeMake((mtp_t_rows + 15u) / 16u, 1, 1), MTLSizeMake(256, 1, 1));
                            if (t0 + 8u < T) fb.barrier();
                        }
                    }
                }
                {
                    const bool use_pq6 = (bh.pre_q6.kind == Q4_LIN_Q6 && bh.pre_q6.M == (bh.m0 + mtp_pre_rows) && bh.pre_q6.K == 2048u);
                    uint32_t sm[5] = {T, mtp_out_v, use_pq6 ? 0u : bh.m0, use_pq6 ? bh.pre_q6.M : mtp_pre_rows, mtp_is_draft ? 0u : 1u};
                    fb.set_pso(eng->p_cert_scatter_pre);
                    fb.set_buf(0, sb, eng->scr.lm_y0);
                    fb.set_buf(1, sb, eng->scr.lm_y1);
                    fb.set_buf(2, bh.top_to_vocab);
                    fb.set_buf(3, b_lg);
                    fb.set_bytes(4, sm, sizeof(sm));
                    fb.dispatch_tgs(MTLSizeMake((bh.m0 + mtp_pre_rows + 255u) / 256u, T, 1), MTLSizeMake(256, 1, 1));
                }
                eng->encode_full_sample(fb, sb, iob, b_lg, T, mtp_out_v, *args);
                timer.mark(fb, "cert_fallback");
                if (fb.commit_and_wait() != 0) return -22;
                if (mtp_is_draft) {
                    const auto *top = (const int32_t *)((const uint8_t *)bh.top_to_vocab.buf.contents + bh.top_to_vocab.offset);
                    const auto *tail = (const int32_t *)((const uint8_t *)bh.tail_to_vocab.buf.contents + bh.tail_to_vocab.offset);
                    const uint32_t prefix = bh.m0 + mtp_pre_rows;
                    auto to_vocab = [&](uint32_t i) { return i < prefix ? top[i] : tail[i - prefix]; };
                    auto *toks = (uint32_t *)(io_base + eng->io_amx_ids_off);
                    auto *ids = (uint32_t *)(io_base + eng->io_topk_ids_off);
                    const auto *counts = (const uint32_t *)(io_base + eng->io_cert_qcnt_off);
                    for (uint32_t t = 0; t < T; ++t) {
                        toks[t] = to_vocab(toks[t]);
                        if (args->sample_write_q) {
                            for (uint32_t j = 0; j < counts[t]; ++j)
                                ids[t * 64u + j] = to_vocab(ids[t * 64u + j]);
                        }
                    }
                }
            }
            timer.resolve();
            const uint32_t *toks = (const uint32_t *)(io_base + eng->io_amx_ids_off);
            const float *prs = (const float *)(io_base + eng->io_amx_vals_off);
            const uint32_t *qcnt = (const uint32_t *)(io_base + eng->io_cert_qcnt_off);
            for (uint32_t t = 0u; t < T; ++t) {
                args->sample_tok_out[t] = toks[t];
                args->sample_prob_out[t] = prs[t];
                args->sample_q_cnt_out[t] = qcnt[t];
            }
            return 0;
        }
        if (!args->cache_only && args->logits_mode != 0u && args->compute_top2 != 0u) {
            const uint32_t *ids = (const uint32_t *)(io_base + eng->io_amx_ids_off);
            const float *prs = (const float *)(io_base + eng->io_amx_vals_off);
            for (uint32_t i = 0u; i < T * 2u; ++i) {
                args->top2_ids[i] = ids[i];
                args->top2_prob[i] = prs[i];
            }
        }
        return 0;
    }
}

int q4_engine_mtp_forward(Q4NativeEngine *eng, const Q4MTPCacheDesc *cache, Q4MTPArgs *args) {
    return q4_mtp_forward_impl(eng, nullptr, cache, nullptr, args);
}

int q4_engine_mtp_sync_and_step(
    Q4NativeEngine *eng,
    const Q4CacheDesc *target_cache,
    const Q4MTPCacheDesc *mtp_cache,
    const Q4MTPSyncArgs *sync_args,
    Q4MTPArgs *step_args
) {
    return q4_mtp_forward_impl(eng, target_cache, mtp_cache, sync_args, step_args);
}

struct Q4MTPChainGateMeta {
    uint32_t step;
    uint32_t write_args;
    uint32_t use_cal_samp;
    uint32_t n_eos;
    uint32_t eos_ids[8];
    float    ema_step_acc;
    float    cal;
    float    tau_s;
    float    rho_next;
    uint32_t next_qsa_score_tgs;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};
static_assert(sizeof(Q4MTPChainGateMeta) == 80u, "Q4MTPChainGateMeta layout mismatch");

int q4_engine_mtp_chain_sample_ex(
    Q4NativeEngine *eng,
    const Q4CacheDesc *target_cache,
    const Q4MTPCacheDesc *cache,
    const Q4MTPSyncArgs *sync_args,
    Q4MTPArgs *args,
    uint32_t chain_len,
    uint32_t save_anchor_after_0,
    const Q4MTPChainGateCfg *gate_cfg,
    uint32_t *n_ok_out
) {
    if (!eng || !eng->mtp.bound || !cache || !args || !n_ok_out) return -1;
    *n_ok_out = 0u;
    const uint32_t upd_T = sync_args ? sync_args->upd_T : 0u;
    if (chain_len == 0u || chain_len > 15u || args->T != 1u || args->tree_mode != 0u || args->cache_only != 0u) return -2;
    if (upd_T + 1u > 16u || eng->has_gpu_embed == 0 || eng->lm_head.tail_n_mats == 0u) return -2;
    if (args->sample_mode != 1u || args->sample_top_k == 0u || args->sample_top_k > 64u) return -2;
    const int kv_idx_mode = (cache->kv_bits == 0u) ? 0 : (cache->kv_bits == 8u ? 1 : (cache->kv_bits == 4u ? 2 : -1));
    if (kv_idx_mode < 0) return -3;

    @autoreleasepool {
        const auto &bm = eng->mtp;
        const auto &bl = bm.layer;
        const auto &bh = eng->lm_head;
        const uint32_t pre_start_pos = (sync_args && upd_T > 0u) ? sync_args->mtp_start_pos : args->start_pos;
        const uint32_t step0_pos = pre_start_pos + upd_T;
        const uint32_t max_end_pos = step0_pos + chain_len;
        const uint32_t rope_off = (uint32_t)(1 + args->rope_delta);
        const uint32_t max_n_groups = max_end_pos / eng->indexer_gs;
        if (max_n_groups > eng->scr.max_groups_cap) {
            const uint32_t new_g = std::max<uint32_t>(max_n_groups, eng->scr.max_groups_cap * 2u);
            eng->scr.build(new_g, bh.m0, bh.m1, bh.n_mats, bh.tail_n_mats);
        }
        id<MTLBuffer> sb = eng->ctx->ensure_scratch(eng->scr.total_bytes);
        if (!sb) return -4;
        id<MTLBuffer> iob = eng->io_buf;
        uint8_t *io_base = (uint8_t *)[iob contents];

        auto b_cos = eng->ctx->wrap(cache->cos_table, true);
        auto b_sin = eng->ctx->wrap(cache->sin_table, true);
        auto c_kc  = eng->ctx->wrap(cache->k_cache, true);
        auto c_vc  = eng->ctx->wrap(cache->v_cache, true);
        auto c_qr  = eng->ctx->wrap(cache->qsa_k_raw, true);
        auto c_qc  = eng->ctx->wrap(cache->qsa_k_cmp, true);
        if (!b_cos.buf || !b_sin.buf || !c_kc.buf || !c_vc.buf || !c_qr.buf || !c_qc.buf) return -5;
        LamqBufRef c_ks{sb, 0, 0}, c_kb{sb, 0, 0}, c_vs{sb, 0, 0}, c_vb{sb, 0, 0};
        if (cache->kv_bits != 0u) {
            c_ks = eng->ctx->wrap(cache->k_scale, true);
            c_kb = eng->ctx->wrap(cache->k_bias, true);
            c_vs = eng->ctx->wrap(cache->v_scale, true);
            c_vb = eng->ctx->wrap(cache->v_bias, true);
            if (!c_ks.buf || !c_kb.buf || !c_vs.buf || !c_vb.buf) return -6;
        }

        const uint32_t T_pre0 = upd_T + 1u;
        int32_t all_tok_ids[16] = {0};
        for (uint32_t t = 0u; t < upd_T; ++t) all_tok_ids[t] = sync_args->upd_token_ids[t];
        all_tok_ids[upd_T] = args->token_ids[0];
        LamqBufRef b_tok0{iob, (NSUInteger)eng->io_ple_off, (NSUInteger)(T_pre0 * 2048u * 2u)};
        LamqBufRef b_hw0{iob, (NSUInteger)eng->io_aux_off, (NSUInteger)(T_pre0 * 8192u * 2u)};
        if (upd_T > 0u) {
            const uint8_t *wide_src = io_base + eng->io_wide_off;
            uint8_t *dst = io_base + eng->io_aux_off;
            if (sync_args->upd_h_from_io != 0u) {
                for (uint32_t t = 0u; t < upd_T; ++t) {
                    if (t == 0u && sync_args->upd_has_prev_h != 0u) {
                        if (!sync_args->upd_prev_h_cpu) return -5;
                        std::memcpy(dst, sync_args->upd_prev_h_cpu, 8192u * 2u);
                    } else {
                        std::memcpy(dst + (size_t)t * 8192u * 2u, wide_src + (size_t)sync_args->upd_h_rows[t] * 8192u * 2u, 8192u * 2u);
                    }
                }
            } else {
                if (!sync_args->upd_h_wide.ptr) return -5;
                std::memcpy(dst, (const void *)(uintptr_t)sync_args->upd_h_wide.ptr, (size_t)upd_T * 8192u * 2u);
            }
            if (args->use_io_h_wide != 0u) {
                std::memcpy(dst + (size_t)upd_T * 8192u * 2u, wide_src + (size_t)args->h_wide_row_off * 8192u * 2u, 8192u * 2u);
            } else {
                if (!args->h_wide.ptr) return -5;
                std::memcpy(dst + (size_t)upd_T * 8192u * 2u, (const void *)(uintptr_t)args->h_wide.ptr, 8192u * 2u);
            }
        } else if (args->use_io_h_wide != 0u) {
            b_hw0 = {iob, (NSUInteger)(eng->io_wide_off + (size_t)args->h_wide_row_off * 8192u * 2u), 8192u * 2u};
        } else {
            if (!args->h_wide.ptr) return -5;
            std::memcpy(io_base + eng->io_aux_off, (const void *)(uintptr_t)args->h_wide.ptr, 8192u * 2u);
        }

        const bool is_draft = (args->logits_mode == 2u && (bm.draft_stage_mats > 0u || bm.draft_tail_mats > 0u));
        const uint32_t st_mats = is_draft ? bm.draft_stage_mats : bh.n_mats;
        const uint32_t st_rows = is_draft ? bm.draft_stage_rows : bh.m1;
        uint32_t t_mats = (is_draft && eng->mtp_pre_only) ? 0u : (is_draft ? bm.draft_tail_mats : bh.tail_n_mats);
        uint32_t t_rows = (is_draft && eng->mtp_pre_only) ? 0u : (is_draft ? bm.draft_tail_rows : bh.tail_m);
        uint32_t prompt_n = 0u;
        if (is_draft) {
            eng->resolve_mtp_draft_tail(t_mats, t_rows, prompt_n);
        }
        const id<MTLComputePipelineState> *st_psos = is_draft ? bm.draft_stage_pso : bh.stage_pso;
        const uint32_t *st_sgs = is_draft ? bm.draft_stage_sg : bh.stage_sg;
        const uint32_t *st_ntgs = is_draft ? bm.draft_stage_ntg : bh.stage_ntg;
        const float fcfg[4] = {args->sample_temp, args->sample_top_p, args->sample_min_p, 0.0f};
        const bool both_f456 = (bl.gu_side.f456_mask != 0u && bl.dn_side.f456_mask != 0u);
        const int32_t zero_ids[16] = {0};

        std::memset(io_base + eng->io_cert_ovf_off, 0, (size_t)chain_len * 64u);
        // An ungated step after an overflow must read a valid token ID.
        std::memset(io_base + eng->io_amx_ids_off, 0, (size_t)chain_len * sizeof(uint32_t));

        const bool use_gate = (gate_cfg != nullptr && gate_cfg->enabled != 0u);
        Q4NativeEngine::Q4GateCtx gctx{};
        if (use_gate) {
            gctx.args_buf = sb;
            gctx.args_off = (NSUInteger)eng->scr.mtp_gate_args;
            gctx.tpl_cpu = (uint32_t *)(io_base + eng->io_mtp_gate_tpl_off);
            gctx.n_slots = 1u;
            gctx.qsa_score_slot = 0;
            std::memset(gctx.tpl_cpu, 0, 64u * 16u);
            std::memset(io_base + eng->io_mtp_gate_state_off, 0, 64u);
        }
        struct GateReset {
            Q4NativeEngine *e;
            ~GateReset() { if (e) e->active_gate = nullptr; }
        } gate_reset{eng};

        LamqMtl4Pass pass;
        if (!pass.begin(eng->ctx, !eng->use_serial)) return -7;
        auto barrier = [&]() { pass.barrier(); };

        // Concurrent target cache rollback / commit_tree alongside step 0!
        if (sync_args && sync_args->target_sync_mode == 1u) {
            int rc_t = q4_encode_rollback(
                eng, pass, target_cache, sync_args->target_n_keep, sync_args->target_start_pos,
                sync_args->gdn_write_off, sync_args->defer_gdn != 0u
            );
            if (rc_t != 0) { pass.commit_and_wait(); return rc_t; }
        } else if (sync_args && sync_args->target_sync_mode == 2u) {
            int rc_t = q4_encode_commit_tree(
                eng, pass, target_cache, sync_args->target_path, sync_args->target_n_keep,
                sync_args->target_start_pos, sync_args->target_is_linear_prefix,
                sync_args->gdn_write_off, sync_args->defer_gdn != 0u
            );
            if (rc_t != 0) { pass.commit_and_wait(); return rc_t; }
        }

        NSUInteger prev_h_off = eng->scr.h_a;
        for (uint32_t step = 0u; step < chain_len; ++step) {
            eng->active_gate = (use_gate && step > 0u) ? &gctx : nullptr;
            const uint32_t cur_pos = step0_pos + step;
            const uint32_t end_pos = cur_pos + 1u;
            const uint32_t n_groups = end_pos / eng->indexer_gs;

            NSUInteger h_cur_off = eng->scr.h_a;
            NSUInteger h_nxt_off = eng->scr.h_b;
            NSUInteger attn_inj_off = eng->scr.hc_inj;
            if (step == 0u) {
                q4_encode_mtp_prefix_and_kv(
                    eng, pass, sb, b_tok0, b_hw0, b_cos, b_sin,
                    c_kc, c_ks, c_kb, c_vc, c_vs, c_vb, c_qr, c_qc,
                    cache, kv_idx_mode, T_pre0, pre_start_pos, rope_off, pre_start_pos + rope_off,
                    false, 1u, all_tok_ids, (upd_T > 0u), false, 0u, 0u
                );
                h_cur_off = eng->scr.h_a + (NSUInteger)upd_T * 8192u * 2u;
                attn_inj_off = eng->scr.hc_inj + (NSUInteger)upd_T * 4u * 2u;
            } else {
                barrier();
                LamqBufRef dev_tok{iob, (NSUInteger)(eng->io_amx_ids_off + (step - 1u) * 4u), 4u};
                LamqBufRef prev_hw{sb, prev_h_off, 8192u * 2u};
                q4_encode_mtp_prefix_and_kv(
                    eng, pass, sb, dev_tok, prev_hw, b_cos, b_sin,
                    c_kc, c_ks, c_kb, c_vc, c_vs, c_vb, c_qr, c_qc,
                    cache, kv_idx_mode, 1u, cur_pos, rope_off, cur_pos + rope_off,
                    false, 2u, zero_ids, false, false, 0u, 0u
                );
            }
            barrier();

            // Snapshot c_qr right after step 0 updates it (before step 1 overwrites speculative slots!).
            if (step == 0u && save_anchor_after_0 != 0u) {
                const uint32_t rw = cache->raw_width ? cache->raw_width : 256u;
                const uint32_t rr = cache->raw_ring;
                Q4Dims scfg{rr, rw, rw, 0u};
                pass.set_pso(eng->p_copy_strided);
                pass.set_buf(0, c_qr);
                pass.set_buf(1, iob, eng->io_mtp_anchor_qr_off);
                pass.set_bytes(2, &scfg, sizeof(scfg));
                pass.dispatch_tgs(MTLSizeMake((rw + 255u) / 256u, rr, 1), MTLSizeMake(256, 1, 1));
            }

            const bool is_sparse = (end_pos > eng->indexer_budget) && (n_groups > 0u);
            const uint32_t keep = std::min<uint32_t>(eng->indexer_budget / eng->indexer_gs, n_groups);
            if (is_sparse) {
                eng->encode_qsa_index(pass, sb, c_qc, {1u, cur_pos, n_groups, 0u}, keep);
            }
            id<MTLComputePipelineState> sgm_st = is_sparse
                ? eng->p_qsa_sparse_sdpa_sgm[kv_idx_mode]
                : eng->p_qsa_dense_sdpa_sgm[kv_idx_mode];
            const bool use_sgm = (sgm_st != nil);
            const uint32_t N_SPLITS = 12u;
            {
                uint32_t meta[14] = {1u, cur_pos, cache->cap, N_SPLITS, keep, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
                id<MTLComputePipelineState> sdpa_st = use_sgm
                    ? sgm_st
                    : (is_sparse ? eng->p_qsa_sparse_sdpa[kv_idx_mode] : eng->p_qsa_dense_sdpa[kv_idx_mode]);
                pass.set_pso(sdpa_st);
                pass.set_buf(0, sb, eng->scr.q_rot);
                pass.set_buf(1, c_kc);
                pass.set_buf(2, c_ks);
                pass.set_buf(3, c_kb);
                pass.set_buf(4, c_vc);
                pass.set_buf(5, c_vs);
                pass.set_buf(6, c_vb);
                pass.set_buf(7, sb, eng->scr.group_ids);
                pass.set_buf(8, sb, eng->scr.o_part);
                pass.set_buf(9, sb, eng->scr.lse_part);
                pass.set_bytes(10, meta, sizeof(meta));
                eng->dispatch_tgs(pass, MTLSizeMake(1, 2u, N_SPLITS), MTLSizeMake(use_sgm ? 128u : 256u, 1, 1));
                barrier();
            }
            {
                Q4Dims cfg{1u, N_SPLITS, 0u, 0u};
                pass.set_pso(eng->p_qsa_merge_gate);
                pass.set_buf(0, sb, eng->scr.o_part);
                pass.set_buf(1, sb, eng->scr.lse_part);
                pass.set_buf(2, sb, eng->scr.gate);
                pass.set_buf(3, sb, eng->scr.attn_gated);
                pass.set_bytes(4, &cfg, sizeof(cfg));
                eng->dispatch_tgs(pass, MTLSizeMake(16u, 1, 1), MTLSizeMake(256, 1, 1));
                barrier();
            }
            eng->encode_linear(pass, bl.qsa_o_proj, 1u, sb, eng->scr.attn_gated, sb, eng->scr.a_out);
            barrier();

            {
                Q4Dims cfg{1u, 1u, 0u, 0u};
                pass.set_pso(eng->p_hc_combine_norm);
                pass.set_buf(0, sb, h_cur_off);
                pass.set_buf(1, sb, eng->scr.a_out);
                pass.set_buf(2, sb, attn_inj_off);
                pass.set_buf(3, bl.mlp_hc.hc_norm);
                pass.set_buf(4, sb, h_nxt_off);
                pass.set_buf(5, sb, eng->scr.h_norm);
                pass.set_bytes(6, &cfg, sizeof(cfg));
                eng->dispatch_tgs(pass, MTLSizeMake(4u, 1, 1), MTLSizeMake(256, 1, 1));
                barrier();
                h_cur_off = h_nxt_off;
                h_nxt_off = eng->scr.h_a;
            }

            eng->encode_hc(pass, bl.mlp_hc, 1u, sb, eng->scr.h_norm, eng->scr.h_in, eng->scr.hc_inj);
            barrier();

            eng->encode_linear(pass, bl.sh_gu, 1u, sb, eng->scr.h_in, sb, eng->scr.sh_gu);
            {
                Q4Dims d{1u, 1u, 2048u, 0u};
                pass.set_pso(eng->p_bf16[0]);
                pass.set_buf(0, sb, eng->scr.h_in);
                pass.set_buf(1, bl.sh_gate_w);
                pass.set_buf(2, sb, eng->scr.sh_gate);
                pass.set_bytes(3, &d, sizeof(d));
                eng->dispatch_tgs(pass, MTLSizeMake(1, 1, 1), MTLSizeMake(128, 1, 1));
            }
            {
                pass.set_pso(bl.router_w_bf16 ? eng->p_router_bf16[0] : eng->p_router_f32[0]);
                pass.set_buf(0, sb, eng->scr.h_in);
                pass.set_buf(1, bl.router_w);
                pass.set_buf(2, sb, eng->scr.r_logits);
                eng->dispatch_tgs(pass, MTLSizeMake(64, 1, 1), MTLSizeMake(128, 1, 1));
            }
            {
                pass.set_pso(eng->p_rht2048);
                pass.set_buf(0, sb, eng->scr.h_in);
                pass.set_buf(1, bl.gu_s_in);
                pass.set_buf(2, sb, eng->scr.xr_gu);
                eng->dispatch_tgs(pass, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
            }
            barrier();

            {
                Q4Dims cfg{1u, 0u, 0u, 0u};
                pass.set_pso(eng->p_sh_swiglu);
                pass.set_buf(0, sb, eng->scr.sh_gu);
                pass.set_buf(1, sb, eng->scr.sh_mid);
                pass.set_bytes(2, &cfg, sizeof(cfg));
                eng->dispatch_tgs(pass, MTLSizeMake(2u, 1, 1), MTLSizeMake(256, 1, 1));
            }
            if (both_f456) {
                Q4Dims pcfg{1u, bl.gu_side.f456_mask, bl.dn_side.f456_mask, 0u};
                pass.set_pso(eng->p_router_top8_plan_f456);
                pass.set_buf(0, sb, eng->scr.r_logits);
                pass.set_buf(1, bl.gu_side.exp_fid);
                pass.set_buf(2, bl.dn_side.exp_fid);
                pass.set_buf(3, sb, eng->scr.r_eids);
                pass.set_buf(4, sb, eng->scr.r_topw);
                pass.set_buf(5, sb, eng->scr.moe_f456_plan);
                pass.set_bytes(6, &pcfg, sizeof(pcfg));
                const bool direct_r3 = pcfg.a == 1u && pcfg.b == 2u && pcfg.c == 2u;
                eng->dispatch_tgs(pass, MTLSizeMake(1, 1, 1), MTLSizeMake(direct_r3 ? 32u : 256u, 1, 1));
                barrier();

                eng->encode_linear(pass, bl.sh_dn, 1u, sb, eng->scr.sh_mid, sb, eng->scr.sh_dn);
                eng->encode_moe_f456(pass, bl.gu_side, 1u, true, sb, eng->scr.xr_gu, eng->scr.gu_out);
                barrier();
            } else {
                pass.set_pso(eng->p_router_top8);
                pass.set_buf(0, sb, eng->scr.r_logits);
                pass.set_buf(1, sb, eng->scr.r_eids);
                pass.set_buf(2, sb, eng->scr.r_topw);
                eng->dispatch_tgs(pass, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
                barrier();

                eng->encode_linear(pass, bl.sh_dn, 1u, sb, eng->scr.sh_mid, sb, eng->scr.sh_dn);
                if (bl.gu_side.f456_mask != 0u || bl.dn_side.f456_mask != 0u) {
                    Q4Dims pcfg{8u, bl.gu_side.f456_mask, bl.dn_side.f456_mask, 0u};
                    pass.set_pso(eng->p_moe_plan_f456);
                    pass.set_buf(0, sb, eng->scr.r_eids);
                    pass.set_buf(1, bl.gu_side.exp_fid);
                    pass.set_buf(2, bl.dn_side.exp_fid);
                    pass.set_buf(3, sb, eng->scr.moe_f456_plan);
                    pass.set_bytes(4, &pcfg, sizeof(pcfg));
                    eng->dispatch_tgs(pass, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
                    barrier();
                }
                if (bl.gu_side.f456_mask != 0u) {
                    eng->encode_moe_f456(pass, bl.gu_side, 1u, true, sb, eng->scr.xr_gu, eng->scr.gu_out);
                } else {
                    eng->encode_moe_side(pass, bl.gu_side, 1u, 8u, sb, eng->scr.xr_gu, eng->scr.r_eids, eng->scr.gu_out);
                }
                barrier();
            }

            {
                pass.set_pso(eng->p_swiglu_rht512);
                pass.set_buf(0, sb, eng->scr.gu_out);
                pass.set_buf(1, bl.dn_s_in_all);
                pass.set_buf(2, sb, eng->scr.r_eids);
                pass.set_buf(3, sb, eng->scr.xr_dn);
                eng->dispatch_tgs(pass, MTLSizeMake(8u, 1, 1), MTLSizeMake(256, 1, 1));
                barrier();
            }
            if (bl.dn_side.f456_mask != 0u) {
                eng->encode_moe_f456(pass, bl.dn_side, 1u, false, sb, eng->scr.xr_dn, eng->scr.dn_out);
            } else {
                eng->encode_moe_side(pass, bl.dn_side, 1u, 1u, sb, eng->scr.xr_dn, eng->scr.r_eids, eng->scr.dn_out);
            }
            barrier();

            {
                Q4Dims cfg{1u, 1u, 0u, 0u};
                pass.set_pso(eng->p_moe_reduce_hc_combine_norm);
                pass.set_buf(0, sb, eng->scr.dn_out);
                pass.set_buf(1, sb, eng->scr.r_topw);
                pass.set_buf(2, sb, eng->scr.sh_dn);
                pass.set_buf(3, sb, eng->scr.sh_gate);
                pass.set_buf(4, sb, h_cur_off);
                pass.set_buf(5, sb, eng->scr.hc_inj);
                pass.set_buf(6, bm.final_mixer.hc_norm);
                pass.set_buf(7, sb, h_nxt_off);
                pass.set_buf(8, sb, eng->scr.h_norm);
                pass.set_bytes(9, &cfg, sizeof(cfg));
                eng->dispatch_tgs(pass, MTLSizeMake(4u, 1, 1), MTLSizeMake(256, 1, 1));
                barrier();
                std::swap(h_cur_off, h_nxt_off);
            }
            prev_h_off = h_cur_off;

            // Only copy final step's h_wide to io_wide_off when running un-gated 2-stage CB mode.
            if (!use_gate && step + 1u == chain_len) {
                Q4Dims cfg{1u, 8192u, 8192u, 0u};
                pass.set_pso(eng->p_copy_strided);
                pass.set_buf(0, sb, h_cur_off);
                pass.set_buf(1, iob, eng->io_wide_off);
                pass.set_bytes(2, &cfg, sizeof(cfg));
                pass.dispatch_tgs(MTLSizeMake(32, 1, 1), MTLSizeMake(256, 1, 1));
            }
            eng->encode_hc(pass, bm.final_mixer, 1u, sb, eng->scr.h_norm, eng->scr.h_final, eng->scr.hc_inj);
            barrier();

            float step_u[16] = {args->sample_u[step], 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
            eng->encode_cert4p1_pruned(
                pass, sb, iob, eng->scr.h_final, 1u,
                st_mats, st_rows, st_psos, st_sgs, st_ntgs,
                t_mats, t_rows,
                args->sample_top_k, 2u, args->sample_write_q, 1u,
                step_u, fcfg,
                iob, eng->io_topk_ids_off, iob, eng->io_topk_probs_off, false,
                is_draft, step, (NSUInteger)(eng->io_cert_ovf_off + (size_t)step * 64u),
                prompt_n
            );

            if (use_gate) {
                eng->active_gate = nullptr;
                barrier();
                Q4MTPChainGateMeta gm{};
                gm.step = step;
                gm.write_args = (step + 1u < chain_len) ? 1u : 0u;
                gm.use_cal_samp = gate_cfg->use_cal_samp;
                gm.n_eos = std::min<uint32_t>(gate_cfg->n_eos, 8u);
                for (uint32_t ei = 0u; ei < gm.n_eos; ++ei) gm.eos_ids[ei] = gate_cfg->eos_ids[ei];
                gm.ema_step_acc = gate_cfg->ema_step_acc;
                gm.cal = gate_cfg->cal;
                gm.tau_s = gate_cfg->tau_step[step];
                gm.rho_next = gate_cfg->rho_next[step];
                const uint32_t next_end_pos = step0_pos + step + 2u;
                const uint32_t next_ng = next_end_pos / eng->indexer_gs;
                gm.next_qsa_score_tgs = (next_ng + 31u) / 32u;
                pass.set_pso(eng->p_mtp_chain_gate);
                pass.set_buf(0, iob, eng->io_amx_ids_off);
                pass.set_buf(1, iob, eng->io_amx_vals_off);
                pass.set_buf(2, iob, eng->io_topk_probs_off);
                pass.set_buf(3, iob, eng->io_cert_qcnt_off);
                pass.set_buf(4, iob, eng->io_cert_ovf_off + (size_t)step * 64u);
                pass.set_buf(5, iob, eng->io_mtp_gate_state_off);
                pass.set_buf(6, iob, eng->io_mtp_gate_tpl_off);
                pass.set_buf(7, sb, eng->scr.mtp_gate_args);
                pass.set_buf(8, sb, eng->scr.moe_f456_plan);
                pass.set_buf(9, sb, eng->scr.cert_surv_cnt);
                pass.set_bytes(10, &gm, sizeof(gm));
                pass.dispatch_tgs(MTLSizeMake(1, 1, 1), MTLSizeMake(64, 1, 1));
            }
        }

        eng->active_gate = nullptr;
        int rc = pass.commit_and_wait();
        if (rc != 0) return -20;

        uint32_t n_ok = 0u;
        args->chain_steps_out = chain_len;
        if (use_gate) {
            const uint32_t *gstate = (const uint32_t *)(io_base + eng->io_mtp_gate_state_off);
            n_ok = std::min<uint32_t>(gstate[1], chain_len);
            // An overflow happens after the KV write. Count this slot for rollback.
            args->chain_steps_out = std::min(chain_len, n_ok + uint32_t(gstate[3] == 1u));
        } else {
            for (uint32_t step = 0u; step < chain_len; ++step) {
                const uint32_t *ovf = (const uint32_t *)(io_base + eng->io_cert_ovf_off + (size_t)step * 64u);
                if (ovf[0] != 0u) break;
                n_ok = step + 1u;
            }
        }
        const uint32_t *toks = (const uint32_t *)(io_base + eng->io_amx_ids_off);
        const float *prs = (const float *)(io_base + eng->io_amx_vals_off);
        const uint32_t *qcnt = (const uint32_t *)(io_base + eng->io_cert_qcnt_off);
        for (uint32_t step = 0u; step < n_ok; ++step) {
            args->sample_tok_out[step] = toks[step];
            args->sample_prob_out[step] = prs[step];
            args->sample_q_cnt_out[step] = qcnt[step];
        }
        *n_ok_out = n_ok;
        return 0;
    }
}

int q4_engine_mtp_chain_sample(
    Q4NativeEngine *eng,
    const Q4CacheDesc *target_cache,
    const Q4MTPCacheDesc *cache,
    const Q4MTPSyncArgs *sync_args,
    Q4MTPArgs *args,
    uint32_t chain_len,
    uint32_t save_anchor_after_0,
    uint32_t *n_ok_out
) {
    return q4_engine_mtp_chain_sample_ex(
        eng, target_cache, cache, sync_args, args, chain_len, save_anchor_after_0, nullptr, n_ok_out
    );
}

int q4_engine_mtp_sync(
    Q4NativeEngine *eng,
    const Q4CacheDesc *target_cache,
    const Q4MTPCacheDesc *mtp_cache,
    const Q4MTPSyncArgs *args
) {
    if (!eng || !eng->model_bound || !args) return -1;
    const bool do_tgt = (args->target_sync_mode != 0u);
    const bool do_upd = (args->upd_T > 0u);
    if (!do_tgt && !do_upd) return 0;
    if (do_upd && (!eng->mtp.bound || !mtp_cache || args->upd_T > 15u)) return -2;

    @autoreleasepool {
        id<MTLBuffer> sb = eng->ctx->ensure_scratch(eng->scr.total_bytes);
        id<MTLBuffer> iob = eng->io_buf;
        if (!sb || !iob) return -3;
        uint8_t *io_base = (uint8_t *)[iob contents];

        int kv_idx_mode = 0;
        bool use_gpu_tok = false;
        LamqBufRef b_tok{iob, (NSUInteger)eng->io_ple_off, 0};
        LamqBufRef b_hw{iob, (NSUInteger)eng->io_aux_off, 0};
        LamqBufRef b_cos{nil, 0, 0}, b_sin{nil, 0, 0};
        LamqBufRef c_kc{nil, 0, 0}, c_ks{sb, 0, 0}, c_kb{sb, 0, 0};
        LamqBufRef c_vc{nil, 0, 0}, c_vs{sb, 0, 0}, c_vb{sb, 0, 0};
        LamqBufRef c_qr{nil, 0, 0}, c_qc{nil, 0, 0};

        if (do_upd) {
            const uint32_t T = args->upd_T;
            kv_idx_mode = (mtp_cache->kv_bits == 0u) ? 0 : (mtp_cache->kv_bits == 8u ? 1 : (mtp_cache->kv_bits == 4u ? 2 : -1));
            if (kv_idx_mode < 0) return -4;
            use_gpu_tok = (args->upd_use_gpu_tok != 0u && eng->has_gpu_embed != 0);
            b_tok = {iob, (NSUInteger)eng->io_ple_off, (NSUInteger)(T * 2048u * 2u)};
            if (!use_gpu_tok) {
                if (!args->upd_tok_emb_cpu) return -5;
                std::memcpy(io_base + eng->io_ple_off, args->upd_tok_emb_cpu, (size_t)T * 2048u * 2u);
            }
            b_hw = {iob, (NSUInteger)eng->io_aux_off, (NSUInteger)(T * 8192u * 2u)};
            if (args->upd_h_from_io != 0u) {
                const uint8_t *wide_src = io_base + eng->io_wide_off;
                uint8_t *dst = io_base + eng->io_aux_off;
                for (uint32_t t = 0u; t < T; ++t) {
                    if (t == 0u && args->upd_has_prev_h != 0u) {
                        if (!args->upd_prev_h_cpu) return -5;
                        std::memcpy(dst, args->upd_prev_h_cpu, 8192u * 2u);
                    } else {
                        std::memcpy(dst + (size_t)t * 8192u * 2u, wide_src + (size_t)args->upd_h_rows[t] * 8192u * 2u, 8192u * 2u);
                    }
                }
            } else {
                if (!args->upd_h_wide.ptr) return -5;
                std::memcpy(io_base + eng->io_aux_off, (const void *)(uintptr_t)args->upd_h_wide.ptr, (size_t)T * 8192u * 2u);
            }
            b_cos = eng->ctx->wrap(mtp_cache->cos_table, true);
            b_sin = eng->ctx->wrap(mtp_cache->sin_table, true);
            c_kc = eng->ctx->wrap(mtp_cache->k_cache, true);
            c_vc = eng->ctx->wrap(mtp_cache->v_cache, true);
            c_qr = eng->ctx->wrap(mtp_cache->qsa_k_raw, true);
            c_qc = eng->ctx->wrap(mtp_cache->qsa_k_cmp, true);
            if (!b_cos.buf || !b_sin.buf || !c_kc.buf || !c_vc.buf || !c_qr.buf || !c_qc.buf) return -6;
            if (mtp_cache->kv_bits != 0u) {
                c_ks = eng->ctx->wrap(mtp_cache->k_scale, true);
                c_kb = eng->ctx->wrap(mtp_cache->k_bias, true);
                c_vs = eng->ctx->wrap(mtp_cache->v_scale, true);
                c_vb = eng->ctx->wrap(mtp_cache->v_bias, true);
                if (!c_ks.buf || !c_kb.buf || !c_vs.buf || !c_vb.buf) return -7;
            }
        }

        LamqMtl4Pass pass;
        if (!pass.begin(eng->ctx, !eng->use_serial)) return -8;

        if (args->target_sync_mode == 1u) {
            int rc = q4_encode_rollback(
                eng, pass, target_cache, args->target_n_keep, args->target_start_pos,
                args->gdn_write_off, args->defer_gdn != 0u
            );
            if (rc != 0) { pass.commit_and_wait(); return rc; }
        } else if (args->target_sync_mode == 2u) {
            int rc = q4_encode_commit_tree(
                eng, pass, target_cache, args->target_path, args->target_n_keep,
                args->target_start_pos, args->target_is_linear_prefix,
                args->gdn_write_off, args->defer_gdn != 0u
            );
            if (rc != 0) { pass.commit_and_wait(); return rc; }
        }

        if (do_upd) {
            const uint32_t rope_off = (uint32_t)(1 + args->mtp_rope_delta);
            const uint32_t rope_start = args->mtp_start_pos + rope_off;
            q4_encode_mtp_prefix_and_kv(
                eng, pass, sb, b_tok, b_hw, b_cos, b_sin,
                c_kc, c_ks, c_kb, c_vc, c_vs, c_vb, c_qr, c_qc,
                mtp_cache, kv_idx_mode, args->upd_T, args->mtp_start_pos, rope_off, rope_start,
                true, use_gpu_tok ? 1u : 0u, args->upd_token_ids
            );
        }

        return (pass.commit_and_wait() == 0) ? 0 : -20;
    }
}

void q4_engine_clear_dynamic_maps(Q4NativeEngine *eng) {
    if (!eng || !eng->ctx) return;
    @autoreleasepool {
        eng->clear_cache_refs();
        for (auto &index : eng->qsa_keys) index = {};
        eng->ctx->clear_dynamic_maps();
    }
}

int q4_engine_register_cache_buffer(Q4NativeEngine *eng, LamqPtrView view, void *buffer) {
    @autoreleasepool {
        return eng && eng->ctx && eng->ctx->register_dynamic_buffer(view, (__bridge id<MTLBuffer>)buffer);
    }
}

void q4_engine_suspend_residency(Q4NativeEngine *eng) {
    if (!eng || !eng->ctx) return;
    @autoreleasepool {
        eng->clear_cache_refs();
        for (auto &index : eng->qsa_keys) index = {};
        eng->ctx->suspend_residency();
    }
}

int q4_engine_set_prefill_queue(Q4NativeEngine *eng, void *queue) {
    if (!eng || !eng->ctx || !eng->ctx->res_file_obj) return 0;
    @autoreleasepool {
        if (@available(macOS 26.0, *)) {
            id<MTLResidencySet> files = (id<MTLResidencySet>)eng->ctx->res_file_obj;
            id<MTLCommandQueue> next = (__bridge id<MTLCommandQueue>)queue;
            if (next && next.device != eng->ctx->device) return 0;
            if (eng->prefill_queue == next) return next != nil;
            if (eng->prefill_queue) [eng->prefill_queue removeResidencySet:files];
            eng->prefill_queue = next;
            // The native queue is idle while MLX submits prefill. Keep the same file
            // residency set on the queue that actually consumes the expert weights.
            if (next) [next addResidencySet:files];
            return next != nil;
        }
        return 0;
    }
}

int q4_engine_set_embed_residency(Q4NativeEngine *eng, uint32_t enabled) {
    if (!eng || !eng->ctx || !eng->embed_dense.buf) return -1;
    // The file mapping stays valid for CPU row reads. Do not bind it in
    // any Metal pass while it is outside the queue's residency set.
    if (enabled) eng->ctx->ensure_resident_static(eng->embed_dense.buf);
    else eng->ctx->remove_resident_static(eng->embed_dense.buf);
    eng->ctx->flush_static_residency();
    eng->has_gpu_embed = enabled != 0u;
    return 0;
}

int q4_engine_sample_io_logits(
    Q4NativeEngine *eng,
    const LamqSampleCfg *cfg,
    const float *u_sample,
    uint32_t *out_tok,
    float *out_prob,
    const uint32_t *eval_tok,
    float *out_eval_prob,
    uint32_t *out_q_cnt,
    uint32_t *out_q_ids,
    float *out_q_probs
) {
    if (!eng || !eng->ctx || !eng->io_buf || !cfg) return -1;
    LamqBufRef b_lg{
        eng->io_buf,
        (NSUInteger)eng->io_logits_off,
        (NSUInteger)((size_t)cfg->T * (size_t)cfg->V * sizeof(float))
    };
    return lamq_metal_sample_buf_f32(
        eng->ctx, cfg, b_lg, u_sample, out_tok, out_prob,
        eval_tok, out_eval_prob, nullptr,
        out_q_cnt, out_q_ids, out_q_probs
    );
}

int q4_engine_verify_io_logits(
    Q4NativeEngine *eng,
    const LamqSampleCfg *cfg,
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
    if (!eng || !eng->ctx || !eng->io_buf || !cfg) return -1;
    if (K > 15u || cfg->T != K + 1u || cfg->V != eng->lm_head.vocab_size ||
        !out_matches || !out_final_tok || (K && !proposals)) return -2;
    // The common verifier takes seven proposals and one bonus row. Reuse
    // the bonus row as the next panel's first distribution on a full match.
    const size_t stride = (size_t)cfg->V * sizeof(float);
    uint32_t start = 0u;
    for (;;) {
        const uint32_t count = std::min(7u, K - start);
        LamqSampleCfg panel = *cfg;
        panel.T = count + 1u;
        LamqBufRef logits{eng->io_buf, eng->io_logits_off + start * stride, panel.T * stride};
        const size_t q_off = (size_t)start * draft_q_stride * sizeof(uint32_t);
        auto shifted = [q_off](LamqPtrView view) -> LamqPtrView {
            if (!view.ptr || q_off >= view.nbytes) return {0, 0};
            return {view.ptr + q_off, view.nbytes - q_off};
        };
        uint32_t matched = 0u;
        const int rc = lamq_metal_verify_buf_f32(
            eng->ctx, &panel, logits, count, proposals ? proposals + start : nullptr,
            draft_q_sel ? draft_q_sel + start : nullptr, draft_mode,
            draft_q_cnt ? draft_q_cnt + start : nullptr, draft_q_stride,
            shifted(draft_q_ids_u32), shifted(draft_q_probs_f32),
            u_accept ? u_accept + start : nullptr, u_final, &matched, out_final_tok
        );
        if (rc != 0) return rc;
        start += matched;
        if (matched < count || start == K) {
            *out_matches = start;
            return 0;
        }
    }
}

int q4_engine_bind_dflash2(
    Q4NativeEngine *eng,
    const char *df2_metal_src,
    const Q4DFlash2Desc *desc,
    char *err_buf,
    size_t err_cap
) {
    if (!eng || !eng->ctx || !eng->model_bound || !df2_metal_src || !desc || desc->n_layers == 0 || desc->n_layers > 8) return -1;
    @autoreleasepool {
        if (lamq_metal_compile_source(eng->ctx, "qwen4_dflash2", df2_metal_src, err_buf, err_cap) != 0) {
            return -2;
        }
        eng->release_drafter_bufs(eng->df2_res_bufs);
        eng->df2 = Q4BoundDF2{};
        auto &df = eng->df2;
        auto *reg = &eng->df2_res_bufs;
        auto get = [&](const char *nm) -> id<MTLComputePipelineState> { return eng->ctx->pso(nm); };
        df.p_rmsnorm    = get("df2_rmsnorm_2048_bf16");
        df.p_gconv      = get("df2_gconv_2tap_bf16");
        df.p_prep_qkv   = get("df2_prep_qkv_rope_bf16");
        df.p_store_kv   = get("df2_store_kv_ring_bf16");
        df.p_sdpa_sk    = get("df2_sw_sdpa_splitk_bf16");
        df.p_sdpa_merge = get("df2_sw_sdpa_merge_bf16");
        df.p_swiglu     = get("df2_swiglu_bf16");
        df.p_res_add    = get("df2_res_add_bf16");
        df.p_init_blk   = get("df2_init_block_bf16");
        df.p_tk_part    = get("df2_topk16_part_f32");
        df.p_tk_merge   = get("df2_topk16_merge_f32");
        df.p_lattice    = get("df2_lattice_scores_f32");
        if (!df.p_rmsnorm || !df.p_gconv || !df.p_prep_qkv || !df.p_store_kv || !df.p_sdpa_sk ||
            !df.p_sdpa_merge || !df.p_swiglu || !df.p_res_add || !df.p_init_blk ||
            !df.p_tk_part || !df.p_tk_merge || !df.p_lattice) {
            if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "missing DFlash2 Metal 4 PSO");
            return -3;
        }

        df.n_layers = desc->n_layers;
        df.inter_size = desc->inter_size;
        df.sliding_window = desc->sliding_window;
        df.is_causal = desc->is_causal;
        df.conv_taps = desc->conv_taps;
        df.cb_bits = desc->cb_bits;
        df.rms_norm_eps = desc->rms_norm_eps;
        df.log_rope_theta = std::log(desc->rope_theta);
        df.out_mult = desc->out_mult;
        df.softcap = desc->softcap;

        df.fc = eng->bind_linear(desc->fc, true, reg);
        df.hidden_norm = eng->wrap_opt(desc->hidden_norm, true, reg);
        df.norm = eng->wrap_opt(desc->norm, true, reg);
        df.mask_emb = eng->wrap_opt(desc->mask_emb, true, reg);
        df.sel_hidden_proj = eng->wrap_opt(desc->sel_hidden_proj, true, reg);
        if (df.cb_bits > 0u) {
            df.pred_w = eng->wrap_opt(desc->pred_w, true, reg);
            df.succ_w = eng->wrap_opt(desc->succ_w, true, reg);
            if (df.cb_bits < 16u) {
                df.pred_sc = eng->wrap_opt(desc->pred_sc, true, reg);
                df.pred_bi = eng->wrap_opt(desc->pred_bi, true, reg);
                df.succ_sc = eng->wrap_opt(desc->succ_sc, true, reg);
                df.succ_bi = eng->wrap_opt(desc->succ_bi, true, reg);
            }
        }
        df.wide_stage_mats = desc->wide_stage_mats;
        df.wide_stage_rows = desc->wide_stage_rows;
        df.wide_tail_mats = desc->wide_tail_mats;
        df.wide_tail_rows = desc->wide_tail_rows;
        if (df.wide_stage_mats > 0u) {
            df.wide_d_ids = eng->wrap_opt(desc->wide_d_ids, true, reg);
            for (int i = 0; i < 8; ++i) {
                if (desc->wide_stage_kname[i] && desc->wide_stage_kname[i][0]) {
                    df.wide_stage_sg[i] = desc->wide_stage_sg[i];
                    df.wide_stage_ntg[i] = desc->wide_stage_ntg[i];
                    df.wide_stage_pso[i] = eng->ctx->pso(desc->wide_stage_kname[i]);
                } else {
                    df.wide_stage_sg[i] = eng->lm_head.stage_sg[i];
                    df.wide_stage_ntg[i] = eng->lm_head.stage_ntg[i];
                    df.wide_stage_pso[i] = eng->lm_head.stage_pso[i];
                }
                if (!df.wide_stage_pso[i]) return -4;
            }
        }
        for (uint32_t li = 0; li < df.n_layers; ++li) {
            const auto &src = desc->layers[li];
            auto &dst = df.layers[li];
            dst.input_ln = eng->wrap_opt(src.input_layernorm, true, reg);
            dst.post_ln = eng->wrap_opt(src.post_attention_layernorm, true, reg);
            dst.q_norm = eng->wrap_opt(src.q_norm, true, reg);
            dst.k_norm = eng->wrap_opt(src.k_norm, true, reg);
            dst.qkv_proj = eng->bind_linear(src.qkv_proj, true, reg);
            dst.kv_proj = eng->bind_linear(src.kv_proj, true, reg);
            dst.o_proj = eng->bind_linear(src.o_proj, true, reg);
            dst.gate_up_proj = eng->bind_linear(src.gate_up_proj, true, reg);
            dst.down_proj = eng->bind_linear(src.down_proj, true, reg);
            if (df.conv_taps == 2u) {
                dst.att_conv_base = eng->wrap_opt(src.att_conv_base, true, reg);
                dst.att_conv_proj = eng->bind_linear(src.att_conv_proj, true, reg);
                dst.mlp_conv_base = eng->wrap_opt(src.mlp_conv_base, true, reg);
                dst.mlp_conv_proj = eng->bind_linear(src.mlp_conv_proj, true, reg);
            }
        }
        df.bound = true;
        return 0;
    }
}

static void q4_encode_df2_append_kv(
    Q4NativeEngine *eng,
    LamqMtl4Pass &pass,
    id<MTLBuffer> sb,
    id<MTLBuffer> iob,
    const LamqBufRef *kr,
    const LamqBufRef *vr,
    const Q4DF2CacheDesc *cache,
    uint32_t T,
    uint32_t start_pos,
    uint32_t eps_u,
    uint32_t lth_u
) {
    const auto &df = eng->df2;
    auto barrier = [&]() { pass.barrier(); };

    eng->encode_linear(pass, df.fc, T, iob, eng->io_aux_off, sb, eng->scr.df2_x_a);
    barrier();

    {
        Q4Dims cfg{T, eps_u, 0u, 0u};
        pass.set_pso(df.p_rmsnorm);
        pass.set_buf(0, sb, eng->scr.df2_x_a);
        pass.set_buf(1, df.hidden_norm);
        pass.set_buf(2, sb, eng->scr.df2_x_b);
        pass.set_bytes(3, &cfg, sizeof(cfg));
        pass.dispatch_tgs(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
        barrier();
    }

    for (uint32_t li = 0; li < df.n_layers; ++li) {
        const NSUInteger kv_off = eng->scr.df2_kv5 + (NSUInteger)li * 8u * 512u * 2u;
        eng->encode_linear(pass, df.layers[li].kv_proj, T, sb, eng->scr.df2_x_b, sb, kv_off);
    }
    barrier();

    const uint32_t rope_off = (uint32_t)((int32_t)start_pos + cache->rope_delta);
    uint32_t meta[7] = {T, start_pos, rope_off, cache->cap, cache->ring_cap, eps_u, lth_u};
    pass.set_pso(df.p_store_kv);
    for (uint32_t li = 0; li < df.n_layers; ++li) {
        const NSUInteger kv_off = eng->scr.df2_kv5 + (NSUInteger)li * 8u * 512u * 2u;
        pass.set_buf(0, sb, kv_off);
        pass.set_buf(1, df.layers[li].k_norm);
        pass.set_buf(2, kr[li]);
        pass.set_buf(3, vr[li]);
        pass.set_bytes(4, meta, sizeof(meta));
        pass.dispatch_tgs(MTLSizeMake(T * 2u, 1, 1), MTLSizeMake(128, 1, 1));
    }
}

static void q4_encode_df2_propose(
    Q4NativeEngine *eng,
    LamqMtl4Pass &pass,
    id<MTLBuffer> sb,
    id<MTLBuffer> iob,
    const LamqBufRef *kr,
    const LamqBufRef *vr,
    uint32_t seen,
    uint32_t cap,
    uint32_t ring_cap,
    int32_t rope_delta,
    uint32_t blk,
    uint32_t anchor_id,
    uint32_t use_gpu_anchor,
    uint32_t eps_u,
    uint32_t lth_u,
    uint32_t om_u,
    uint32_t sc_u
) {
    const auto &df = eng->df2;
    const uint32_t gamma = blk - 1u;
    auto barrier = [&]() { pass.barrier(); };

    NSUInteger x_cur = eng->scr.df2_x_a;
    NSUInteger x_nxt = eng->scr.df2_x_b;

    {
        const uint32_t use_gpu = (use_gpu_anchor != 0u && eng->has_gpu_embed != 0) ? 1u : 0u;
        Q4Dims cfg{blk, use_gpu, (uint32_t)eng->has_gpu_rows, anchor_id};
        pass.set_pso(df.p_init_blk);
        pass.set_buf(0, iob, eng->io_ple_off);
        pass.set_buf(1, eng->has_gpu_embed ? eng->embed_dense.buf : sb,
                     eng->has_gpu_embed ? eng->embed_dense.offset : 0);
        pass.set_buf(2, eng->embed_rows.buf ? eng->embed_rows.buf : sb,
                     eng->embed_rows.buf ? eng->embed_rows.offset : 0);
        pass.set_buf(3, df.mask_emb);
        pass.set_buf(4, sb, x_cur);
        pass.set_bytes(5, &cfg, sizeof(cfg));
        pass.dispatch_tgs(MTLSizeMake(blk * 8u, 1, 1), MTLSizeMake(256, 1, 1));
        barrier();
    }

    const uint32_t rope_off = (uint32_t)((int32_t)seen + rope_delta);
    uint32_t qkv_meta[4] = {blk, rope_off, eps_u, lth_u};
    uint32_t sdpa_meta[7] = {blk, seen, cap, ring_cap, df.sliding_window, df.is_causal, 8u};

    for (uint32_t li = 0; li < df.n_layers; ++li) {
        const auto &bl = df.layers[li];

        {
            Q4Dims cfg{blk, eps_u, 0u, 0u};
            pass.set_pso(df.p_rmsnorm);
            pass.set_buf(0, sb, x_cur);
            pass.set_buf(1, bl.input_ln);
            pass.set_buf(2, sb, eng->scr.df2_u);
            pass.set_bytes(3, &cfg, sizeof(cfg));
            pass.dispatch_tgs(MTLSizeMake(blk, 1, 1), MTLSizeMake(256, 1, 1));
            barrier();
        }

        NSUInteger qkv_in = eng->scr.df2_u;
        if (df.conv_taps == 2u) {
            eng->encode_linear(pass, bl.att_conv_proj, blk, sb, eng->scr.df2_u, sb, eng->scr.df2_conv_c);
            barrier();
            Q4Dims cfg{blk, 0u, 0u, 0u};
            pass.set_pso(df.p_gconv);
            pass.set_buf(0, sb, eng->scr.df2_u);
            pass.set_buf(1, sb, eng->scr.df2_conv_c);
            pass.set_buf(2, bl.att_conv_base);
            pass.set_buf(3, sb, x_cur);
            pass.set_buf(4, sb, eng->scr.df2_u2);
            pass.set_bytes(5, &cfg, sizeof(cfg));
            pass.dispatch_tgs(MTLSizeMake(blk * 8u, 1, 1), MTLSizeMake(256, 1, 1));
            barrier();
            qkv_in = eng->scr.df2_u2;
        }

        eng->encode_linear(pass, bl.qkv_proj, blk, sb, qkv_in, sb, eng->scr.df2_qkv);
        barrier();
        {
            pass.set_pso(df.p_prep_qkv);
            pass.set_buf(0, sb, eng->scr.df2_qkv);
            pass.set_buf(1, bl.q_norm);
            pass.set_buf(2, bl.k_norm);
            pass.set_buf(3, sb, eng->scr.df2_q_rot);
            pass.set_buf(4, sb, eng->scr.df2_k_blk);
            pass.set_buf(5, sb, eng->scr.df2_v_blk);
            pass.set_bytes(6, qkv_meta, sizeof(qkv_meta));
            pass.dispatch_tgs(MTLSizeMake(blk * 18u, 1, 1), MTLSizeMake(128, 1, 1));
            barrier();
        }
        {
            pass.set_pso(df.p_sdpa_sk);
            pass.set_buf(0, sb, eng->scr.df2_q_rot);
            pass.set_buf(1, kr[li]);
            pass.set_buf(2, vr[li]);
            pass.set_buf(3, sb, eng->scr.df2_k_blk);
            pass.set_buf(4, sb, eng->scr.df2_v_blk);
            pass.set_buf(5, sb, eng->scr.o_part);
            pass.set_buf(6, sb, eng->scr.lse_part);
            pass.set_bytes(7, sdpa_meta, sizeof(sdpa_meta));
            pass.dispatch_tgs(MTLSizeMake(1, blk * 2u, 8), MTLSizeMake(256, 1, 1));
            barrier();
        }
        {
            Q4Dims cfg{blk, 8u, 0u, 0u};
            pass.set_pso(df.p_sdpa_merge);
            pass.set_buf(0, sb, eng->scr.o_part);
            pass.set_buf(1, sb, eng->scr.lse_part);
            pass.set_buf(2, sb, eng->scr.df2_att);
            pass.set_bytes(3, &cfg, sizeof(cfg));
            pass.dispatch_tgs(MTLSizeMake(blk * 16u, 1, 1), MTLSizeMake(128, 1, 1));
            barrier();
        }
        eng->encode_linear(pass, bl.o_proj, blk, sb, eng->scr.df2_att, sb, eng->scr.df2_u);
        barrier();

        if (df.conv_taps == 2u) {
            Q4Dims cfg{blk, 1u, 1u, 0u};
            pass.set_pso(df.p_gconv);
            pass.set_buf(0, sb, eng->scr.df2_u);
            pass.set_buf(1, sb, eng->scr.df2_conv_c);
            pass.set_buf(2, bl.att_conv_base);
            pass.set_buf(3, sb, x_cur);
            pass.set_buf(4, sb, x_nxt);
            pass.set_bytes(5, &cfg, sizeof(cfg));
            pass.dispatch_tgs(MTLSizeMake(blk * 8u, 1, 1), MTLSizeMake(256, 1, 1));
        } else {
            Q4Dims cfg{blk * 2048u, 0u, 0u, 0u};
            pass.set_pso(df.p_res_add);
            pass.set_buf(0, sb, x_cur);
            pass.set_buf(1, sb, eng->scr.df2_u);
            pass.set_buf(2, sb, x_nxt);
            pass.set_bytes(3, &cfg, sizeof(cfg));
            pass.dispatch_tgs(MTLSizeMake(blk * 8u, 1, 1), MTLSizeMake(256, 1, 1));
        }
        barrier();
        std::swap(x_cur, x_nxt);

        {
            Q4Dims cfg{blk, eps_u, 0u, 0u};
            pass.set_pso(df.p_rmsnorm);
            pass.set_buf(0, sb, x_cur);
            pass.set_buf(1, bl.post_ln);
            pass.set_buf(2, sb, eng->scr.df2_u);
            pass.set_bytes(3, &cfg, sizeof(cfg));
            pass.dispatch_tgs(MTLSizeMake(blk, 1, 1), MTLSizeMake(256, 1, 1));
            barrier();
        }
        NSUInteger mlp_in = eng->scr.df2_u;
        if (df.conv_taps == 2u) {
            eng->encode_linear(pass, bl.mlp_conv_proj, blk, sb, eng->scr.df2_u, sb, eng->scr.df2_conv_c);
            barrier();
            Q4Dims cfg{blk, 0u, 0u, 0u};
            pass.set_pso(df.p_gconv);
            pass.set_buf(0, sb, eng->scr.df2_u);
            pass.set_buf(1, sb, eng->scr.df2_conv_c);
            pass.set_buf(2, bl.mlp_conv_base);
            pass.set_buf(3, sb, x_cur);
            pass.set_buf(4, sb, eng->scr.df2_u2);
            pass.set_bytes(5, &cfg, sizeof(cfg));
            pass.dispatch_tgs(MTLSizeMake(blk * 8u, 1, 1), MTLSizeMake(256, 1, 1));
            barrier();
            mlp_in = eng->scr.df2_u2;
        }
        eng->encode_linear(pass, bl.gate_up_proj, blk, sb, mlp_in, sb, eng->scr.df2_gu);
        barrier();
        {
            Q4Dims cfg{blk, df.inter_size, 0u, 0u};
            pass.set_pso(df.p_swiglu);
            pass.set_buf(0, sb, eng->scr.df2_gu);
            pass.set_buf(1, sb, eng->scr.df2_mid);
            pass.set_bytes(2, &cfg, sizeof(cfg));
            pass.dispatch_tgs(MTLSizeMake((blk * df.inter_size + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
            barrier();
        }
        eng->encode_linear(pass, bl.down_proj, blk, sb, eng->scr.df2_mid, sb, eng->scr.df2_u);
        barrier();
        if (df.conv_taps == 2u) {
            Q4Dims cfg{blk, 1u, 1u, 0u};
            pass.set_pso(df.p_gconv);
            pass.set_buf(0, sb, eng->scr.df2_u);
            pass.set_buf(1, sb, eng->scr.df2_conv_c);
            pass.set_buf(2, bl.mlp_conv_base);
            pass.set_buf(3, sb, x_cur);
            pass.set_buf(4, sb, x_nxt);
            pass.set_bytes(5, &cfg, sizeof(cfg));
            pass.dispatch_tgs(MTLSizeMake(blk * 8u, 1, 1), MTLSizeMake(256, 1, 1));
        } else {
            Q4Dims cfg{blk * 2048u, 0u, 0u, 0u};
            pass.set_pso(df.p_res_add);
            pass.set_buf(0, sb, x_cur);
            pass.set_buf(1, sb, eng->scr.df2_u);
            pass.set_buf(2, sb, x_nxt);
            pass.set_bytes(3, &cfg, sizeof(cfg));
            pass.dispatch_tgs(MTLSizeMake(blk * 8u, 1, 1), MTLSizeMake(256, 1, 1));
        }
        barrier();
        std::swap(x_cur, x_nxt);
    }

    const NSUInteger pred_in_off = x_cur + 2048u * 2u;
    {
        Q4Dims cfg{gamma, eps_u, 0u, 0u};
        pass.set_pso(df.p_rmsnorm);
        pass.set_buf(0, sb, pred_in_off);
        pass.set_buf(1, df.norm);
        pass.set_buf(2, sb, eng->scr.h_final);
        pass.set_bytes(3, &cfg, sizeof(cfg));
        pass.dispatch_tgs(MTLSizeMake(gamma, 1, 1), MTLSizeMake(256, 1, 1));
        barrier();
    }

    const auto &bh = eng->lm_head;
    const bool has_cert = (bh.tail_n_mats > 0u);
    const bool is_wide = (df.wide_stage_mats > 0u || df.wide_tail_mats > 0u);
    const uint32_t st_mats = is_wide ? df.wide_stage_mats : bh.n_mats;
    const uint32_t st_rows = is_wide ? df.wide_stage_rows : bh.m1;
    const id<MTLComputePipelineState> *st_psos = is_wide ? df.wide_stage_pso : bh.stage_pso;
    const uint32_t *st_sgs = is_wide ? df.wide_stage_sg : bh.stage_sg;
    const uint32_t *st_ntgs = is_wide ? df.wide_stage_ntg : bh.stage_ntg;
    id<MTLComputePipelineState> st_pso = st_psos[gamma - 1u];
    const uint32_t sg = st_sgs[gamma - 1u];
    const uint32_t ntg = st_ntgs[gamma - 1u];

    if (has_cert) {
        const uint32_t t_mats = is_wide ? df.wide_tail_mats : bh.tail_n_mats;
        const uint32_t t_rows = is_wide ? df.wide_tail_rows : bh.tail_m;
        const float fcfg[4] = {df.out_mult, df.softcap, 0.0f, 0.0f};
        eng->encode_cert4p1_pruned(
            pass, sb, iob, eng->scr.h_final, gamma,
            st_mats, st_rows, st_psos, st_sgs, st_ntgs,
            t_mats, t_rows,
            16u, 1u, 0u, 1u,
            nullptr, fcfg,
            sb, eng->scr.df2_cand_ids, sb, eng->scr.df2_unary, true
        );
        barrier();
    } else {
        const uint32_t out_v = is_wide ? (bh.m0 + st_rows) : bh.vocab_size;
        {
            Q4Dims d{gamma, bh.m0, 2048u, 0u};
            pass.set_pso(bh.b0_is_bf16 ? eng->p_lm_bf16[gamma - 1u] : eng->p_lm_fp16[gamma - 1u]);
            pass.set_buf(0, sb, eng->scr.h_final);
            pass.set_buf(1, bh.b0_dense);
            pass.set_buf(2, sb, eng->scr.lm_y0);
            pass.set_bytes(3, &d, sizeof(d));
            pass.dispatch_tgs(MTLSizeMake((bh.m0 + 7u) / 8u, 1, 1), MTLSizeMake(128, 1, 1));
        }
        {
            Q4Dims d{gamma, 0u, 0u, 0u};
            pass.set_pso(eng->p_rht2048_multi);
            pass.set_buf(0, sb, eng->scr.h_final);
            pass.set_buf(1, bh.s_in);
            pass.set_buf(2, sb, eng->scr.lm_xr);
            pass.set_bytes(3, &d, sizeof(d));
            pass.dispatch_tgs(MTLSizeMake(st_mats * gamma, 1, 1), MTLSizeMake(256, 1, 1));
        }
        {
            Q4Dims d{gamma, 256u, 2048u, 0u};
            pass.set_pso(eng->p_bf16[gamma - 1u]);
            pass.set_buf(0, sb, eng->scr.h_final);
            pass.set_buf(1, df.sel_hidden_proj);
            pass.set_buf(2, sb, eng->scr.df2_hsel);
            pass.set_bytes(3, &d, sizeof(d));
            pass.dispatch_tgs(MTLSizeMake(32, 1, 1), MTLSizeMake(128, 1, 1));
        }
        barrier();

        {
            uint32_t meta[3] = {st_rows, st_mats, ntg};
            pass.set_pso(st_pso);
            pass.set_buf(0, sb, eng->scr.lm_xr);
            pass.set_buf(1, bh.codes);
            pass.set_buf(2, bh.scales);
            pass.set_buf(3, bh.levels);
            pass.set_buf(4, bh.dims);
            for (int i = 0; i < 7; ++i) {
                pass.set_buf((NSUInteger)(5 + i), bh.luts[i]);
            }
            pass.set_bytes(12, meta, sizeof(meta));
            pass.set_buf(13, sb, eng->scr.lm_y1);
            pass.dispatch_tgs(MTLSizeMake(ntg, 1, 1), MTLSizeMake(sg * 32u, 1, 1));
            barrier();
        }
        if (is_wide) {
            Q4Dims cfg{gamma, bh.m0, st_rows, 0u};
            pass.set_pso(eng->p_concat_logits);
            pass.set_buf(0, sb, eng->scr.lm_y0);
            pass.set_buf(1, sb, eng->scr.lm_y1);
            pass.set_buf(2, iob, eng->io_logits_off);
            pass.set_bytes(3, &cfg, sizeof(cfg));
            pass.dispatch_tgs(MTLSizeMake((out_v + 255u) / 256u, gamma, 1), MTLSizeMake(256, 1, 1));
        } else {
            Q4Dims cfg{gamma, bh.vocab_size, bh.m0, bh.m1};
            pass.set_pso(eng->p_lm_scatter);
            pass.set_buf(0, sb, eng->scr.lm_y0);
            pass.set_buf(1, sb, eng->scr.lm_y1);
            pass.set_buf(2, bh.inv_perm);
            pass.set_buf(3, iob, eng->io_logits_off);
            pass.set_bytes(4, &cfg, sizeof(cfg));
            pass.dispatch_tgs(MTLSizeMake((bh.vocab_size + 255u) / 256u, gamma, 1), MTLSizeMake(256, 1, 1));
        }
        barrier();

        {
            Q4Dims cfg{gamma, out_v, 64u, 0u};
            pass.set_pso(df.p_tk_part);
            pass.set_buf(0, iob, eng->io_logits_off);
            pass.set_buf(1, sb, eng->scr.df2_tk_ids);
            pass.set_buf(2, sb, eng->scr.df2_tk_vals);
            pass.set_bytes(3, &cfg, sizeof(cfg));
            pass.dispatch_tgs(MTLSizeMake(64, gamma, 1), MTLSizeMake(256, 1, 1));
            barrier();
        }
        {
            uint32_t mmeta[5] = {gamma, 1024u, is_wide ? 1u : 0u, om_u, sc_u};
            pass.set_pso(df.p_tk_merge);
            pass.set_buf(0, sb, eng->scr.df2_tk_ids);
            pass.set_buf(1, sb, eng->scr.df2_tk_vals);
            pass.set_buf(2, is_wide ? df.wide_d_ids.buf : sb, is_wide ? df.wide_d_ids.offset : 0);
            pass.set_buf(3, sb, eng->scr.df2_cand_ids);
            pass.set_buf(4, sb, eng->scr.df2_unary);
            pass.set_bytes(5, mmeta, sizeof(mmeta));
            pass.dispatch_tgs(MTLSizeMake(gamma, 1, 1), MTLSizeMake(256, 1, 1));
            barrier();
        }
    }
    {
        uint32_t lmeta[3] = {gamma, anchor_id, df.cb_bits};
        id<MTLBuffer> psc = df.pred_sc.buf ? df.pred_sc.buf : sb;
        id<MTLBuffer> pbi = df.pred_bi.buf ? df.pred_bi.buf : sb;
        id<MTLBuffer> ssc = df.succ_sc.buf ? df.succ_sc.buf : sb;
        id<MTLBuffer> sbi = df.succ_bi.buf ? df.succ_bi.buf : sb;
        pass.set_pso(df.p_lattice);
        pass.set_buf(0, sb, eng->scr.df2_hsel);
        pass.set_buf(1, sb, eng->scr.df2_cand_ids);
        pass.set_buf(2, sb, eng->scr.df2_unary);
        pass.set_buf(3, df.pred_w);
        pass.set_buf(4, psc, df.pred_sc.buf ? df.pred_sc.offset : 0);
        pass.set_buf(5, pbi, df.pred_bi.buf ? df.pred_bi.offset : 0);
        pass.set_buf(6, df.succ_w);
        pass.set_buf(7, ssc, df.succ_sc.buf ? df.succ_sc.offset : 0);
        pass.set_buf(8, sbi, df.succ_bi.buf ? df.succ_bi.offset : 0);
        pass.set_buf(9, sb, eng->scr.df2_scores);
        pass.set_bytes(10, lmeta, sizeof(lmeta));
        pass.dispatch_tgs(MTLSizeMake(gamma, 16, 1), MTLSizeMake(256, 1, 1));
    }
}

static int q4_df2_check_cert_overflow(
    Q4NativeEngine *eng,
    id<MTLBuffer> sb,
    id<MTLBuffer> iob,
    uint32_t gamma,
    uint32_t anchor_id,
    uint32_t om_u,
    uint32_t sc_u
) {
    const auto &bh = eng->lm_head;
    if (bh.tail_n_mats == 0u) return 0;
    const uint32_t *ovf = (const uint32_t *)((const uint8_t *)[iob contents] + eng->io_cert_ovf_off);
    bool any_ovf = false;
    for (uint32_t t = 0u; t < gamma; ++t) if (ovf[t] != 0u) any_ovf = true;
    if (!any_ovf) return 0;

    const auto &df = eng->df2;
    const bool is_wide = (df.wide_stage_mats > 0u || df.wide_tail_mats > 0u);
    const uint32_t st_rows = is_wide ? df.wide_stage_rows : bh.m1;
    const uint32_t t_mats = is_wide ? df.wide_tail_mats : bh.tail_n_mats;
    const uint32_t t_rows = is_wide ? df.wide_tail_rows : bh.tail_m;
    const uint32_t out_v = is_wide ? (bh.m0 + st_rows + t_rows) : bh.vocab_size;
    LamqBufRef b_lg{iob, (NSUInteger)eng->io_logits_off, (NSUInteger)((size_t)gamma * out_v * 4u)};

    LamqMtl4Pass fb;
    if (!fb.begin(eng->ctx, !eng->use_serial)) return -21;
    if (t_mats > 0u && t_rows > 0u) {
        uint32_t fm[5] = {t_rows, t_mats, out_v, bh.m0 + st_rows, is_wide ? 0u : 1u};
        fb.set_pso(eng->p_cert_full[gamma - 1u]);
        fb.set_buf(0, sb, eng->scr.lm_xr_tail);
        fb.set_buf(1, bh.tail_hi4);
        fb.set_buf(2, bh.tail_lo1);
        fb.set_buf(3, bh.tail_scales);
        fb.set_buf(4, bh.tail_lut32);
        fb.set_buf(5, bh.tail_mat_ends);
        fb.set_buf(6, bh.tail_to_vocab);
        fb.set_buf(7, b_lg);
        fb.set_bytes(8, fm, sizeof(fm));
        fb.dispatch_tgs(MTLSizeMake((t_rows + 15u) / 16u, 1, 1), MTLSizeMake(256, 1, 1));
    }
    {
        uint32_t sm[5] = {gamma, out_v, bh.m0, st_rows, is_wide ? 0u : 1u};
        fb.set_pso(eng->p_cert_scatter_pre);
        fb.set_buf(0, sb, eng->scr.lm_y0);
        fb.set_buf(1, sb, eng->scr.lm_y1);
        fb.set_buf(2, bh.top_to_vocab);
        fb.set_buf(3, b_lg);
        fb.set_bytes(4, sm, sizeof(sm));
        fb.dispatch_tgs(MTLSizeMake((bh.m0 + st_rows + 255u) / 256u, gamma, 1), MTLSizeMake(256, 1, 1));
    }
    fb.barrier();
    {
        Q4Dims cfg{gamma, out_v, 64u, 0u};
        fb.set_pso(df.p_tk_part);
        fb.set_buf(0, iob, eng->io_logits_off);
        fb.set_buf(1, sb, eng->scr.df2_tk_ids);
        fb.set_buf(2, sb, eng->scr.df2_tk_vals);
        fb.set_bytes(3, &cfg, sizeof(cfg));
        fb.dispatch_tgs(MTLSizeMake(64, gamma, 1), MTLSizeMake(256, 1, 1));
        fb.barrier();
    }
    {
        uint32_t mmeta[5] = {gamma, 1024u, is_wide ? 1u : 0u, om_u, sc_u};
        fb.set_pso(df.p_tk_merge);
        fb.set_buf(0, sb, eng->scr.df2_tk_ids);
        fb.set_buf(1, sb, eng->scr.df2_tk_vals);
        fb.set_buf(2, is_wide ? df.wide_d_ids.buf : sb, is_wide ? df.wide_d_ids.offset : 0);
        fb.set_buf(3, sb, eng->scr.df2_cand_ids);
        fb.set_buf(4, sb, eng->scr.df2_unary);
        fb.set_bytes(5, mmeta, sizeof(mmeta));
        fb.dispatch_tgs(MTLSizeMake(gamma, 1, 1), MTLSizeMake(256, 1, 1));
        fb.barrier();
    }
    {
        uint32_t lmeta[3] = {gamma, anchor_id, df.cb_bits};
        id<MTLBuffer> psc = df.pred_sc.buf ? df.pred_sc.buf : sb;
        id<MTLBuffer> pbi = df.pred_bi.buf ? df.pred_bi.buf : sb;
        id<MTLBuffer> ssc = df.succ_sc.buf ? df.succ_sc.buf : sb;
        id<MTLBuffer> sbi = df.succ_bi.buf ? df.succ_bi.buf : sb;
        fb.set_pso(df.p_lattice);
        fb.set_buf(0, sb, eng->scr.df2_hsel);
        fb.set_buf(1, sb, eng->scr.df2_cand_ids);
        fb.set_buf(2, sb, eng->scr.df2_unary);
        fb.set_buf(3, df.pred_w);
        fb.set_buf(4, psc, df.pred_sc.buf ? df.pred_sc.offset : 0);
        fb.set_buf(5, pbi, df.pred_bi.buf ? df.pred_bi.offset : 0);
        fb.set_buf(6, df.succ_w);
        fb.set_buf(7, ssc, df.succ_sc.buf ? df.succ_sc.offset : 0);
        fb.set_buf(8, sbi, df.succ_bi.buf ? df.succ_bi.offset : 0);
        fb.set_buf(9, sb, eng->scr.df2_scores);
        fb.set_bytes(10, lmeta, sizeof(lmeta));
        fb.dispatch_tgs(MTLSizeMake(gamma, 16, 1), MTLSizeMake(256, 1, 1));
    }
    return (fb.commit_and_wait() == 0) ? 0 : -22;
}

int q4_engine_df2_append_kv(
    Q4NativeEngine *eng,
    const Q4DF2CacheDesc *cache,
    LamqPtrView aux_hidden,
    uint32_t T,
    uint32_t start_pos,
    uint32_t use_io_aux
) {
    if (!eng || !eng->df2.bound || !cache || T == 0u || T > 8u || (!use_io_aux && !aux_hidden.ptr)) return -1;
    @autoreleasepool {
        const auto &df = eng->df2;
        id<MTLBuffer> sb = eng->ctx->ensure_scratch(eng->scr.total_bytes);
        id<MTLBuffer> iob = eng->io_buf;
        if (!sb || !iob) return -2;

        if (!use_io_aux) {
            uint8_t *io_base = (uint8_t *)[iob contents];
            std::memcpy(io_base + eng->io_aux_off, (const void *)(uintptr_t)aux_hidden.ptr, (size_t)T * df.fc.K * 2u);
        }

        LamqBufRef kr[8], vr[8];
        for (uint32_t li = 0; li < df.n_layers; ++li) {
            kr[li] = eng->ctx->wrap(cache->k_ring[li], true);
            vr[li] = eng->ctx->wrap(cache->v_ring[li], true);
            if (!kr[li].buf || !vr[li].buf) return -3;
        }

        uint32_t eps_u = 0u, lth_u = 0u;
        std::memcpy(&eps_u, &df.rms_norm_eps, 4u);
        std::memcpy(&lth_u, &df.log_rope_theta, 4u);

        LamqMtl4Pass pass;
        if (!pass.begin(eng->ctx, !eng->use_serial)) return -9;
        q4_encode_df2_append_kv(eng, pass, sb, iob, kr, vr, cache, T, start_pos, eps_u, lth_u);
        return (pass.commit_and_wait() == 0) ? 0 : -10;
    }
}

int q4_engine_df2_propose(Q4NativeEngine *eng, const Q4DF2CacheDesc *cache, Q4DF2ProposeArgs *args) {
    if (!eng || !eng->df2.bound || !cache || !args) return -1;
    const uint32_t blk = args->blk_len;
    if (blk < 2u || blk > 8u || eng->df2.cb_bits == 0u) return -2;
    const bool use_gpu = (args->use_gpu_anchor != 0u && eng->has_gpu_embed != 0);
    if (!use_gpu && !args->anchor_emb_cpu && !args->anchor_emb.ptr) return -2;
    const uint32_t gamma = blk - 1u;

    @autoreleasepool {
        const auto &df = eng->df2;
        id<MTLBuffer> sb = eng->ctx->ensure_scratch(eng->scr.total_bytes);
        id<MTLBuffer> iob = eng->io_buf;
        if (!sb || !iob) return -3;

        if (!use_gpu) {
            uint8_t *io_base = (uint8_t *)[iob contents];
            const void *src = args->anchor_emb_cpu ? args->anchor_emb_cpu : (const void *)(uintptr_t)args->anchor_emb.ptr;
            std::memcpy(io_base + eng->io_ple_off, src, 2048u * 2u);
        }

        LamqBufRef kr[8], vr[8];
        for (uint32_t li = 0; li < df.n_layers; ++li) {
            kr[li] = eng->ctx->wrap(cache->k_ring[li], true);
            vr[li] = eng->ctx->wrap(cache->v_ring[li], true);
            if (!kr[li].buf || !vr[li].buf) return -4;
        }

        uint32_t eps_u = 0u, lth_u = 0u, om_u = 0u, sc_u = 0u;
        std::memcpy(&eps_u, &df.rms_norm_eps, 4u);
        std::memcpy(&lth_u, &df.log_rope_theta, 4u);
        std::memcpy(&om_u, &df.out_mult, 4u);
        std::memcpy(&sc_u, &df.softcap, 4u);

        LamqMtl4Pass pass;
        if (!pass.begin(eng->ctx, !eng->use_serial)) return -19;
        q4_encode_df2_propose(
            eng, pass, sb, iob, kr, vr,
            cache->seen, cache->cap, cache->ring_cap, cache->rope_delta,
            blk, args->anchor_id, use_gpu ? 1u : 0u, eps_u, lth_u, om_u, sc_u
        );
        if (pass.commit_and_wait() != 0) return -20;
        if (q4_df2_check_cert_overflow(eng, sb, iob, gamma, args->anchor_id, om_u, sc_u) != 0) return -21;

        const uint8_t *sb_ptr = (const uint8_t *)[sb contents];
        std::memcpy(args->cand_ids_out, sb_ptr + eng->scr.df2_cand_ids, (size_t)gamma * 16u * sizeof(int32_t));
        std::memcpy(args->scores_out, sb_ptr + eng->scr.df2_scores, (size_t)gamma * 16u * 16u * sizeof(float));
        return 0;
    }
}

int q4_engine_df2_sync_propose(
    Q4NativeEngine *eng,
    const Q4CacheDesc *target_cache,
    const Q4DF2CacheDesc *df2_cache,
    Q4DF2SyncProposeArgs *args
) {
    if (!eng || !eng->df2.bound || !df2_cache || !args) return -1;
    const uint32_t blk = args->blk_len;
    const uint32_t n_keep = args->n_keep;
    if (blk < 2u || blk > 8u || n_keep == 0u || n_keep > 8u || eng->df2.cb_bits == 0u) return -2;
    const bool use_gpu = (args->use_gpu_anchor != 0u && eng->has_gpu_embed != 0);
    if (!use_gpu && !args->anchor_emb_cpu) return -2;
    if (!args->use_io_aux && !args->aux_hidden.ptr) return -2;
    const uint32_t gamma = blk - 1u;

    @autoreleasepool {
        const auto &df = eng->df2;
        id<MTLBuffer> sb = eng->ctx->ensure_scratch(eng->scr.total_bytes);
        id<MTLBuffer> iob = eng->io_buf;
        if (!sb || !iob) return -3;

        uint8_t *io_base = (uint8_t *)[iob contents];
        if (!args->use_io_aux) {
            std::memcpy(io_base + eng->io_aux_off, (const void *)(uintptr_t)args->aux_hidden.ptr, (size_t)n_keep * df.fc.K * 2u);
        }
        if (!use_gpu) {
            std::memcpy(io_base + eng->io_ple_off, args->anchor_emb_cpu, 2048u * 2u);
        }

        LamqBufRef kr[8], vr[8];
        for (uint32_t li = 0; li < df.n_layers; ++li) {
            kr[li] = eng->ctx->wrap(df2_cache->k_ring[li], true);
            vr[li] = eng->ctx->wrap(df2_cache->v_ring[li], true);
            if (!kr[li].buf || !vr[li].buf) return -4;
        }

        uint32_t eps_u = 0u, lth_u = 0u, om_u = 0u, sc_u = 0u;
        std::memcpy(&eps_u, &df.rms_norm_eps, 4u);
        std::memcpy(&lth_u, &df.log_rope_theta, 4u);
        std::memcpy(&om_u, &df.out_mult, 4u);
        std::memcpy(&sc_u, &df.softcap, 4u);

        LamqMtl4Pass pass;
        if (!pass.begin(eng->ctx, !eng->use_serial)) return -19;

        if (args->do_rollback != 0u) {
            int rc = q4_encode_rollback(eng, pass, target_cache, n_keep, args->start_pos);
            if (rc != 0) { pass.commit_and_wait(); return rc; }
        }

        q4_encode_df2_append_kv(eng, pass, sb, iob, kr, vr, df2_cache, n_keep, args->start_pos, eps_u, lth_u);
        pass.barrier();
        q4_encode_df2_propose(
            eng, pass, sb, iob, kr, vr,
            args->start_pos + n_keep, df2_cache->cap, df2_cache->ring_cap, df2_cache->rope_delta,
            blk, args->anchor_id, use_gpu ? 1u : 0u, eps_u, lth_u, om_u, sc_u
        );

        if (pass.commit_and_wait() != 0) return -20;
        if (q4_df2_check_cert_overflow(eng, sb, iob, gamma, args->anchor_id, om_u, sc_u) != 0) return -21;

        const uint8_t *sb_ptr = (const uint8_t *)[sb contents];
        std::memcpy(args->cand_ids_out, sb_ptr + eng->scr.df2_cand_ids, (size_t)gamma * 16u * sizeof(int32_t));
        std::memcpy(args->scores_out, sb_ptr + eng->scr.df2_scores, (size_t)gamma * 16u * 16u * sizeof(float));
        return 0;
    }
}

int q4_engine_profile_stages(
    Q4NativeEngine *eng,
    const Q4CacheDesc *cache,
    uint32_t T,
    uint32_t start_pos,
    double *out_ms_16
) {
    if (!eng || !eng->model_bound || eng->n_layers == 0u || !cache || !out_ms_16 || T == 0u || T > 16u) return -1;
    const int kv_idx_mode = (cache->kv_bits == 0u) ? 0 : (cache->kv_bits == 8u ? 1 : (cache->kv_bits == 4u ? 2 : -1));
    if (kv_idx_mode < 0) return -2;
    @autoreleasepool {
        const uint32_t end_pos = start_pos + T;
        const uint32_t n_groups = end_pos / eng->indexer_gs;
        if (n_groups > eng->scr.max_groups_cap) {
            eng->scr.build(std::max<uint32_t>(n_groups, eng->scr.max_groups_cap * 2u), eng->lm_head.m0, eng->lm_head.m1, eng->lm_head.n_mats, eng->lm_head.tail_n_mats);
        }
        id<MTLBuffer> sb = eng->ctx->ensure_scratch(eng->scr.total_bytes);
        id<MTLBuffer> iob = eng->io_buf;
        if (!sb || !iob) return -3;
        for (int i = 0; i < 16; ++i) out_ms_16[i] = 0.0;

        auto time_cb = [&](auto &&fn) -> double {
            LamqMtl4Pass pass;
            if (!pass.begin(eng->ctx, !eng->use_serial)) return 0.0;
            fn(pass);
            pass.commit_and_wait();
            return eng->ctx->last_gpu_ms;
        };

        out_ms_16[0] = time_cb([&](LamqMtl4Pass &pass) {
            for (uint32_t li = 0; li < eng->n_layers; ++li) {
                for (const auto *hc : {&eng->layers[li].attn_hc, &eng->layers[li].mlp_hc}) {
                    eng->encode_linear(pass, hc->dn, T, sb, eng->scr.h_norm, sb, eng->scr.hc_dn);
                }
            }
        });
        out_ms_16[1] = time_cb([&](LamqMtl4Pass &pass) {
            for (uint32_t li = 0; li < eng->n_layers; ++li) {
                for (const auto *hc : {&eng->layers[li].attn_hc, &eng->layers[li].mlp_hc}) {
                    const NSUInteger ntg = (hc->up.kind == Q4_LIN_Q6 || hc->up.kind == Q4_LIN_Q4) ? 128u : 256u;
                    id<MTLComputePipelineState> wide_pso = (hc->up.kind == Q4_LIN_Q4) ? eng->p_hc_upmix_q4_wide
                                                         : (hc->up.kind == Q4_LIN_Q6) ? eng->p_hc_upmix_q6_wide : eng->p_hc_upmix_q8_wide;
                    const NSUInteger dn_off = (NSUInteger)eng->scr.hc_dn;
                    if (T > 8u && wide_pso != nil) {
                        Q4Dims cfg{hc->dn.M, hc->use_combine, T, 0u};
                        pass.set_pso(wide_pso);
                        pass.set_buf(0, sb, dn_off);
                        pass.set_buf(1, hc->up.w0);
                        pass.set_buf(2, hc->up.w1);
                        pass.set_buf(3, hc->up.w2);
                        pass.set_buf(4, sb, eng->scr.h_norm);
                        pass.set_buf(5, sb, eng->scr.h_in);
                        pass.set_buf(6, sb, eng->scr.hc_inj);
                        pass.set_bytes(7, &cfg, sizeof(cfg));
                        pass.dispatch_tgs(MTLSizeMake(ntg, 1, 1), MTLSizeMake(128, 1, 1));
                    } else {
                        Q4Dims cfg{hc->dn.M, hc->use_combine, 0u, 0u};
                        for (uint32_t t0 = 0u; t0 < T; t0 += 8u) {
                            const uint32_t tc = std::min<uint32_t>(8u, T - t0);
                            pass.set_pso((hc->up.kind == Q4_LIN_Q4) ? eng->p_hc_upmix_q4[tc - 1u]
                                        : (hc->up.kind == Q4_LIN_Q6) ? eng->p_hc_upmix_q6[tc - 1u] : eng->p_hc_upmix_q8[tc - 1u]);
                            pass.set_buf(0, sb, dn_off + (NSUInteger)t0 * hc->dn.M * 2u);
                            pass.set_buf(1, hc->up.w0);
                            pass.set_buf(2, hc->up.w1);
                            pass.set_buf(3, hc->up.w2);
                            pass.set_buf(4, sb, eng->scr.h_norm + (NSUInteger)t0 * 8192u * 2u);
                            pass.set_buf(5, sb, eng->scr.h_in + (NSUInteger)t0 * 2048u * 2u);
                            pass.set_buf(6, sb, eng->scr.hc_inj + (NSUInteger)t0 * 4u * 2u);
                            pass.set_bytes(7, &cfg, sizeof(cfg));
                            pass.dispatch_tgs(MTLSizeMake(ntg, 1, 1), MTLSizeMake(128, 1, 1));
                        }
                    }
                }
            }
        });
        out_ms_16[2] = time_cb([&](LamqMtl4Pass &pass) {
            Q4Dims cfg{T, 1u, 0u, 0u};
            pass.set_pso(eng->p_hc_combine_norm);
            for (uint32_t li = 0; li < eng->n_layers; ++li) {
                const auto &bl = eng->layers[li];
                pass.set_buf(0, sb, eng->scr.h_a);
                pass.set_buf(1, sb, eng->scr.a_out);
                pass.set_buf(2, sb, eng->scr.hc_inj);
                pass.set_buf(3, bl.mlp_hc.hc_norm);
                pass.set_buf(4, sb, eng->scr.h_b);
                pass.set_buf(5, sb, eng->scr.h_norm);
                pass.set_bytes(6, &cfg, sizeof(cfg));
                pass.dispatch_tgs(MTLSizeMake(T * 4u, 1, 1), MTLSizeMake(256, 1, 1));
                pass.set_buf(3, bl.attn_hc.hc_norm);
                pass.dispatch_tgs(MTLSizeMake(T * 4u, 1, 1), MTLSizeMake(256, 1, 1));
            }
        });
        out_ms_16[3] = time_cb([&](LamqMtl4Pass &pass) {
            for (uint32_t li = 0; li < eng->n_layers; ++li) {
                if (!eng->layers[li].is_full_attn)
                    eng->encode_linear(pass, eng->layers[li].gdn_qkvz, T, sb, eng->scr.h_in, sb, eng->scr.qkvz);
            }
        });
        out_ms_16[4] = time_cb([&](LamqMtl4Pass &pass) {
            for (uint32_t li = 0; li < eng->n_layers; ++li) {
                if (!eng->layers[li].is_full_attn)
                    eng->encode_linear(pass, eng->layers[li].gdn_out_proj, T, sb, eng->scr.core, sb, eng->scr.a_out);
            }
        });
        out_ms_16[5] = time_cb([&](LamqMtl4Pass &pass) {
            for (uint32_t li = 0; li < eng->n_layers; ++li) {
                const auto &bl = eng->layers[li];
                if (bl.is_full_attn) continue;
                auto c_gr = eng->ctx->wrap(cache->gdn_rec[li], true);
                auto c_gc = eng->ctx->wrap(cache->gdn_conv[li], true);
                eng->encode_bf16_raw(pass, bl.gdn_in_proj_ab, T, 64u, 2048u, sb, eng->scr.h_in, sb, eng->scr.ab);
                Q4Dims pc{T, bl.gdn_qkvz.M, 0u, 0u};
                pass.set_pso(eng->p_gdn_pre);
                pass.set_buf(0, sb, eng->scr.qkvz);
                pass.set_buf(1, c_gc);
                pass.set_buf(2, bl.gdn_conv_w);
                pass.set_buf(3, sb, eng->scr.x_gdn);
                pass.set_buf(4, sb, 0);
                pass.set_buf(5, sb, 0);
                pass.set_bytes(6, &pc, sizeof(pc));
                pass.dispatch_tgs(MTLSizeMake(64, 1, 1), MTLSizeMake(128, 1, 1));
                Q4GdnCfg sc = q4_make_gdn_cfg(T, 0u, 0u, 0u, nullptr);
                pass.set_pso(eng->p_gdn_step);
                pass.set_buf(0, sb, eng->scr.x_gdn);
                pass.set_buf(1, sb, eng->scr.ab);
                pass.set_buf(2, bl.gdn_A_exp_neg);
                pass.set_buf(3, bl.gdn_dt_bias);
                pass.set_buf(4, c_gr);
                pass.set_buf(5, sb, eng->scr.y_gdn);
                pass.set_buf(6, c_gr);
                pass.set_bytes(7, &sc, sizeof(sc));
                pass.set_buf(8, sb, 0);
                pass.dispatch_tgs(MTLSizeMake(1, 4, 32), MTLSizeMake(32, 8, 1));
                Q4Dims poc{T, bl.gdn_qkvz.M, 8192u, (uint32_t)bl.gdn_gate_sigmoid};
                pass.set_pso(eng->p_gdn_post);
                pass.set_buf(0, sb, eng->scr.y_gdn);
                pass.set_buf(1, sb, eng->scr.qkvz);
                pass.set_buf(2, bl.gdn_norm_w);
                pass.set_buf(3, sb, eng->scr.core);
                pass.set_bytes(4, &poc, sizeof(poc));
                pass.dispatch_tgs(MTLSizeMake(T * 32u, 1, 1), MTLSizeMake(128, 1, 1));
            }
        });
        out_ms_16[6] = time_cb([&](LamqMtl4Pass &pass) {
            for (uint32_t li = 0; li < eng->n_layers; ++li) {
                const auto &bl = eng->layers[li];
                if (!bl.is_full_attn) continue;
                eng->encode_linear(pass, bl.qsa_q_proj, T, sb, eng->scr.h_in, sb, eng->scr.q_raw);
                if (bl.qsa_kv_idx_lin.kind != Q4_LIN_NONE) {
                    eng->encode_linear(pass, bl.qsa_kv_idx_lin, T, sb, eng->scr.h_in, sb, eng->scr.kv_idx);
                } else {
                    eng->encode_bf16_raw(pass, bl.qsa_kv_idx_w, T, 1664u, 2048u, sb, eng->scr.h_in, sb, eng->scr.kv_idx);
                }
                eng->encode_linear(pass, bl.qsa_o_proj, T, sb, eng->scr.attn_gated, sb, eng->scr.a_out);
            }
        });
        const bool is_sparse = (end_pos > eng->indexer_budget);
        const uint32_t keep = std::min<uint32_t>(eng->indexer_budget / eng->indexer_gs, n_groups);
        if (is_sparse) {
            const bool screen = eng->use_qsa_screen(T, n_groups, keep);
            out_ms_16[7] = time_cb([&](LamqMtl4Pass &pass) {
                for (uint32_t li = 0; li < eng->n_layers; ++li) {
                    if (!eng->layers[li].is_full_attn) continue;
                    auto c_qc = eng->ctx->wrap(cache->qsa_k_cmp[li], true);
                    eng->encode_qsa_score(pass, {T, start_pos, n_groups, 0u},
                        {sb, eng->scr.iq_rot, T * 1024u}, c_qc,
                        {sb, eng->scr.qsa_scores, (NSUInteger)T * n_groups * 4u}, sb,
                        screen ? &eng->qsa_keys[eng->layers[li].qsa_slot] : nullptr);
                    pass.barrier();
                }
            });
            out_ms_16[8] = time_cb([&](LamqMtl4Pass &pass) {
                for (uint32_t li = 0; li < eng->n_layers; ++li) {
                    if (!eng->layers[li].is_full_attn) continue;
                    eng->encode_qsa_topk(pass, T, n_groups, keep,
                        {sb, eng->scr.qsa_scores, (NSUInteger)T * n_groups * 4u},
                        {sb, eng->scr.group_ids, T * keep * 4u}, sb);
                    pass.barrier();
                }
            });
        }
        out_ms_16[9] = time_cb([&](LamqMtl4Pass &pass) {
            id<MTLComputePipelineState> sgm_st = is_sparse
                ? eng->p_qsa_sparse_sdpa_sgm[kv_idx_mode]
                : eng->p_qsa_dense_sdpa_sgm[kv_idx_mode];
            const bool use_sgm = (sgm_st != nil);
            const bool use_dense_m = (!use_sgm && !is_sparse && T >= 2u && eng->p_qsa_dense_sdpa_m[kv_idx_mode][0] != nil);
            const uint32_t sdpa_tb = (T <= 4u) ? T : ((T <= 6u) ? 3u : 4u);
            const uint32_t sdpa_ng = use_dense_m ? ((T + sdpa_tb - 1u) / sdpa_tb) : T;
            const uint32_t sdpa_splits = use_sgm
                ? ((T <= 2u) ? 12u : 6u)
                : (use_dense_m ? ((sdpa_ng == 1u) ? 16u : 12u) : ((T <= 2u) ? 12u : 8u));
            for (uint32_t li = 0; li < eng->n_layers; ++li) {
                if (!eng->layers[li].is_full_attn) continue;
                auto c_kc = eng->ctx->wrap(cache->k_cache[li], true);
                auto c_vc = eng->ctx->wrap(cache->v_cache[li], true);
                LamqBufRef c_ks{sb,0,0}, c_kb{sb,0,0}, c_vs{sb,0,0}, c_vb{sb,0,0};
                if (cache->kv_bits != 0u) {
                    c_ks = eng->ctx->wrap(cache->k_scale[li], true); c_kb = eng->ctx->wrap(cache->k_bias[li], true);
                    c_vs = eng->ctx->wrap(cache->v_scale[li], true); c_vb = eng->ctx->wrap(cache->v_bias[li], true);
                }
                uint32_t meta[14] = {T, start_pos, cache->cap, sdpa_splits, keep};
                id<MTLComputePipelineState> sdpa_st = use_sgm
                    ? sgm_st
                    : (is_sparse
                        ? eng->p_qsa_sparse_sdpa[kv_idx_mode]
                        : (use_dense_m ? eng->p_qsa_dense_sdpa_m[kv_idx_mode][sdpa_tb - 2u]
                                       : eng->p_qsa_dense_sdpa[kv_idx_mode]));
                pass.set_pso(sdpa_st);
                pass.set_buf(0, sb, eng->scr.q_rot);
                pass.set_buf(1, c_kc); pass.set_buf(2, c_ks); pass.set_buf(3, c_kb);
                pass.set_buf(4, c_vc); pass.set_buf(5, c_vs); pass.set_buf(6, c_vb);
                pass.set_buf(7, sb, eng->scr.group_ids); pass.set_buf(8, sb, eng->scr.o_part); pass.set_buf(9, sb, eng->scr.lse_part);
                pass.set_bytes(10, meta, sizeof(meta));
                pass.dispatch_tgs(MTLSizeMake(1, sdpa_ng * 2u, sdpa_splits), MTLSizeMake(use_sgm ? 128u : 256u, 1, 1));
                pass.barrier();
                Q4Dims mcfg{T, sdpa_splits, 0u, 0u};
                pass.set_pso(eng->p_qsa_merge_gate);
                pass.set_buf(0, sb, eng->scr.o_part);
                pass.set_buf(1, sb, eng->scr.lse_part);
                pass.set_buf(2, sb, eng->scr.gate);
                pass.set_buf(3, sb, eng->scr.attn_gated);
                pass.set_bytes(4, &mcfg, sizeof(mcfg));
                pass.dispatch_tgs(MTLSizeMake(T * 16u, 1, 1), MTLSizeMake(256, 1, 1));
            }
        });
        out_ms_16[10] = time_cb([&](LamqMtl4Pass &pass) {
            for (uint32_t li = 0; li < eng->n_layers; ++li) {
                const auto &bl = eng->layers[li];
                eng->encode_linear(pass, bl.sh_gu, T, sb, eng->scr.h_in, sb, eng->scr.sh_gu);
                eng->encode_linear(pass, bl.sh_dn, T, sb, eng->scr.sh_mid, sb, eng->scr.sh_dn);
                eng->encode_router(pass, bl.router_w, bl.router_w_bf16 != 0, T, sb, eng->scr.h_in, sb, eng->scr.r_logits);
                pass.set_pso(eng->p_rht2048);
                pass.set_buf(0, sb, eng->scr.h_in); pass.set_buf(1, bl.gu_s_in); pass.set_buf(2, sb, eng->scr.xr_gu);
                pass.dispatch_tgs(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
            }
        });
        time_cb([&](LamqMtl4Pass &pass) {
            const auto &bl = eng->layers[0];
            pass.set_pso(eng->p_router_top8);
            pass.set_buf(0, sb, eng->scr.r_logits); pass.set_buf(1, sb, eng->scr.r_eids); pass.set_buf(2, sb, eng->scr.r_topw);
            pass.dispatch_tgs(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
            if (T > 1u && bl.gu_side.pso_plan != nil) {
                pass.barrier();
                uint32_t pm[1] = {T * 8u};
                pass.set_pso(bl.gu_side.pso_plan);
                pass.set_buf(0, sb, eng->scr.r_eids); pass.set_buf(1, bl.gu_side.exp_fid);
                pass.set_bytes(2, pm, sizeof(pm)); pass.set_buf(3, sb, eng->scr.moe_plan);
                pass.dispatch_tgs(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
            }
        });
        out_ms_16[11] = time_cb([&](LamqMtl4Pass &pass) {
            for (uint32_t li = 0; li < eng->n_layers; ++li) {
                const auto &bl = eng->layers[li];
                if (bl.gu_side.f456_mask != 0u) {
                    Q4Dims pcfg{T * 8u, bl.gu_side.f456_mask, bl.dn_side.f456_mask, 0u};
                    pass.set_pso(eng->p_moe_plan_f456);
                    pass.set_buf(0, sb, eng->scr.r_eids);
                    pass.set_buf(1, bl.gu_side.exp_fid);
                    pass.set_buf(2, bl.dn_side.exp_fid);
                    pass.set_buf(3, sb, eng->scr.moe_f456_plan);
                    pass.set_bytes(4, &pcfg, sizeof(pcfg));
                    pass.dispatch_tgs(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
                    pass.barrier();
                    eng->encode_moe_f456(pass, bl.gu_side, T, true, sb, eng->scr.xr_gu, eng->scr.gu_out);
                    pass.barrier();
                } else {
                    eng->encode_moe_side(pass, bl.gu_side, T, 8u, sb, eng->scr.xr_gu,
                        (T == 1u) ? eng->scr.r_eids : eng->scr.moe_plan, eng->scr.gu_out);
                }
            }
        });
        out_ms_16[12] = time_cb([&](LamqMtl4Pass &pass) {
            for (uint32_t li = 0; li < eng->n_layers; ++li) {
                pass.set_pso(eng->p_swiglu_rht512);
                pass.set_buf(0, sb, eng->scr.gu_out);
                pass.set_buf(1, eng->layers[li].dn_s_in_all);
                pass.set_buf(2, sb, eng->scr.r_eids);
                pass.set_buf(3, sb, eng->scr.xr_dn);
                pass.dispatch_tgs(MTLSizeMake(T * 8u, 1, 1), MTLSizeMake(256, 1, 1));
            }
        });
        out_ms_16[13] = time_cb([&](LamqMtl4Pass &pass) {
            for (uint32_t li = 0; li < eng->n_layers; ++li) {
                const auto &bl = eng->layers[li];
                if (bl.dn_side.f456_mask != 0u) {
                    Q4Dims pcfg{T * 8u, bl.gu_side.f456_mask, bl.dn_side.f456_mask, 0u};
                    pass.set_pso(eng->p_moe_plan_f456);
                    pass.set_buf(0, sb, eng->scr.r_eids);
                    pass.set_buf(1, bl.gu_side.exp_fid);
                    pass.set_buf(2, bl.dn_side.exp_fid);
                    pass.set_buf(3, sb, eng->scr.moe_f456_plan);
                    pass.set_bytes(4, &pcfg, sizeof(pcfg));
                    pass.dispatch_tgs(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
                    pass.barrier();
                    eng->encode_moe_f456(pass, bl.dn_side, T, false, sb, eng->scr.xr_dn, eng->scr.dn_out);
                    pass.barrier();
                } else {
                    eng->encode_moe_side(pass, bl.dn_side, T, 1u, sb, eng->scr.xr_dn,
                        (T == 1u) ? eng->scr.r_eids : eng->scr.moe_plan, eng->scr.dn_out);
                }
            }
        });
        out_ms_16[14] = time_cb([&](LamqMtl4Pass &pass) {
            const auto &bh = eng->lm_head;
            eng->encode_hc(pass, eng->final_mixer, T, sb, eng->scr.h_norm, eng->scr.h_final, eng->scr.hc_inj);
            pass.barrier();
            if (bh.tail_n_mats > 0u) {
                eng->encode_cert4p1_pruned(
                    pass, sb, iob, eng->scr.h_final, T,
                    bh.n_mats, bh.m1, bh.stage_pso, bh.stage_sg, bh.stage_ntg,
                    bh.tail_n_mats, bh.tail_m,
                    1u, 0u, 0u, 1u, nullptr, nullptr,
                    iob, eng->io_topk_ids_off, iob, eng->io_topk_probs_off, false
                );
                return;
            }
            for (uint32_t t0 = 0u; t0 < T; t0 += 8u) {
                const uint32_t tc = std::min<uint32_t>(8u, T - t0);
                {
                    Q4Dims d{tc, bh.m0, 2048u, 0u};
                    pass.set_pso(bh.b0_is_bf16 ? eng->p_lm_bf16[tc - 1u] : eng->p_lm_fp16[tc - 1u]);
                    pass.set_buf(0, sb, eng->scr.h_final + (NSUInteger)t0 * 2048u * 2u); pass.set_buf(1, bh.b0_dense);
                    pass.set_buf(2, sb, eng->scr.lm_y0 + (NSUInteger)t0 * bh.m0 * 4u); pass.set_bytes(3, &d, sizeof(d));
                    pass.dispatch_tgs(MTLSizeMake((bh.m0 + 7u) / 8u, 1, 1), MTLSizeMake(128, 1, 1));
                }
                {
                    Q4Dims d{tc, 0u, 0u, 0u};
                    pass.set_pso(eng->p_rht2048_multi);
                    pass.set_buf(0, sb, eng->scr.h_final + (NSUInteger)t0 * 2048u * 2u); pass.set_buf(1, bh.s_in);
                    pass.set_buf(2, sb, eng->scr.lm_xr); pass.set_bytes(3, &d, sizeof(d));
                    pass.dispatch_tgs(MTLSizeMake(bh.n_mats * tc, 1, 1), MTLSizeMake(256, 1, 1));
                }
                pass.barrier();
                {
                    const uint32_t sg = bh.stage_sg[tc - 1u], ntg = bh.stage_ntg[tc - 1u];
                    uint32_t meta[3] = {bh.m1, bh.n_mats, ntg};
                    pass.set_pso(bh.stage_pso[tc - 1u]);
                    pass.set_buf(0, sb, eng->scr.lm_xr);
                    pass.set_buf(1, bh.codes); pass.set_buf(2, bh.scales);
                    pass.set_buf(3, bh.levels); pass.set_buf(4, bh.dims);
                    for (int i = 0; i < 7; ++i) pass.set_buf((NSUInteger)(5 + i), bh.luts[i]);
                    pass.set_bytes(12, meta, sizeof(meta)); pass.set_buf(13, sb, eng->scr.lm_y1 + (NSUInteger)t0 * bh.m1 * 4u);
                    pass.dispatch_tgs(MTLSizeMake(ntg, 1, 1), MTLSizeMake(sg * 32u, 1, 1));
                }
                pass.barrier();
            }
            {
                Q4Dims cfg{T, bh.vocab_size, bh.m0, bh.m1};
                pass.set_pso(eng->p_lm_scatter);
                pass.set_buf(0, sb, eng->scr.lm_y0); pass.set_buf(1, sb, eng->scr.lm_y1);
                pass.set_buf(2, bh.inv_perm); pass.set_buf(3, iob, eng->io_logits_off);
                pass.set_bytes(4, &cfg, sizeof(cfg));
                pass.dispatch_tgs(MTLSizeMake((bh.vocab_size + 255u) / 256u, T, 1), MTLSizeMake(256, 1, 1));
            }
            pass.barrier();
            {
                Q4Dims cfg{T, bh.vocab_size, 64u, 0u};
                pass.set_pso(eng->p_argmax_part);
                pass.set_buf(0, iob, eng->io_logits_off); pass.set_buf(1, iob, eng->io_amx_pids_off);
                pass.set_buf(2, iob, eng->io_amx_pvals_off); pass.set_bytes(3, &cfg, sizeof(cfg));
                pass.dispatch_tgs(MTLSizeMake(64, T, 1), MTLSizeMake(256, 1, 1));
                pass.barrier();
                pass.set_pso(eng->p_argmax_reduce);
                pass.set_buf(0, iob, eng->io_amx_pids_off); pass.set_buf(1, iob, eng->io_amx_pvals_off);
                pass.set_buf(2, iob, eng->io_amx_ids_off); pass.set_buf(3, iob, eng->io_amx_vals_off);
                pass.set_bytes(4, &cfg, sizeof(cfg));
                pass.dispatch_tgs(MTLSizeMake(T, 1, 1), MTLSizeMake(64, 1, 1));
            }
        });
        return 0;
    }
}

} // extern "C"
