#pragma once

#import "qwen4_metal.h"
#import "qwen4_ane.h"
#include <dispatch/dispatch.h>
#include <errno.h>
#include <unistd.h>
#include <algorithm>
#include <cstring>
#include <vector>

struct Q4Dims {
    uint32_t a, b, c, d;
};

struct Q4ColdReadReq {
    int32_t fd;
    const uint8_t *mm_ptr; /* non-null -> memcpy, null -> pread(fd, off) */
    uint64_t file_off;
    uint8_t *dst;
    uint32_t nbytes;
};

static inline bool q4_pread_exact(int fd, uint8_t *dst, size_t nbytes, uint64_t offset) {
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

static inline bool q4_read_cold_parallel(Q4ColdReadReq *reqs, uint32_t n_reqs) {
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

struct Q4PrefillState;

struct Q4PrefillAccess {
    LamqMetalContext *ctx = nullptr;
    id<MTLBuffer> io_buf = nil;
    size_t io_logits_off = 0;
    uint32_t n_layers = 0;
    uint32_t n_gdn = 0, n_qsa = 0, n_ple = 0;
    uint32_t indexer_budget = 2048;
    uint32_t indexer_gs = 4;
    uint32_t vocab_size = 0;
    int32_t has_gpu_embed = 0;
    int32_t has_gpu_rows = 0;
    int32_t is_split = 0;
    bool use_serial = false;
    LamqBufRef embed_dense{nil, 0, 0};
    LamqBufRef embed_rows{nil, 0, 0};
    const Q4BoundHC *final_mixer = nullptr;
    Q4BoundLayer *layers = nullptr;
    const Q4BoundMTP *mtp = nullptr;
    const Q4BoundDF2 *df2 = nullptr;
    Q4PrefillState **prefill_slot = nullptr;
    uint32_t *delta_count = nullptr;
};

void q4_prefill_destroy(Q4PrefillState *state, LamqMetalContext *ctx);
bool q4_internal_get_prefill_access(Q4NativeEngine *eng, Q4PrefillAccess &out);
const Q4PrefillState *q4_internal_get_prefill_state(const Q4NativeEngine *eng);
void q4_internal_invalidate_qsa_key(Q4NativeEngine *eng, int32_t qsa_slot, uint32_t pos);
int q4_internal_encode_last_logits(
    Q4NativeEngine *eng,
    LamqMtl4Pass &pass,
    id<MTLBuffer> h_final_buf,
    NSUInteger h_final_off,
    LamqBufRef b_logits
);

struct Q4AneSlotBuffers {
    id<MTLBuffer> x_buf = nil;
    uint32_t x_stride = 0;
    id<MTLBuffer> x_scale_buf = nil;
    NSUInteger x_scale_off = 0;
    id<MTLBuffer> y_buf = nil;
    id<MTLBuffer> status_buf = nil;
};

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
);
bool q4_ane_internal_is_retired(const Q4AneContext *ane);
void *q4_ane_internal_launch_async(
    Q4AneContext *ane,
    uint32_t layer_idx,
    uint32_t slot,
    uint32_t M,
    uint64_t wait_gpu_sig
);
bool q4_ane_internal_wait_job(Q4AneContext *ane, void *job_handle, double started_ms);
void q4_ane_internal_drain_job(Q4AneContext *ane, void *job_handle);
void q4_ane_internal_record_served(Q4AneContext *ane);
void q4_ane_internal_report_nonfinite(Q4AneContext *ane);
void q4_ane_internal_commit_gpu_sig(Q4AneContext *ane, uint64_t new_gpu_sig);
void q4_ane_internal_finish_2x(Q4AneContext *ane, double total_ms, double gpu_ms);
