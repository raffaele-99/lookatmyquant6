#import "qwen4_metal.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

struct Q4Dims {
    uint32_t a, b, c, d;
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
    size_t h_final = 0, lm_xr = 0, lm_y0 = 0, lm_y1 = 0;
    size_t mtp_en = 0, mtp_hn = 0, mtp_pe = 0, mtp_ph = 0;
    size_t df2_x_a = 0, df2_x_b = 0, df2_u = 0, df2_u2 = 0, df2_conv_c = 0;
    size_t df2_qkv = 0, df2_q_rot = 0, df2_k_blk = 0, df2_v_blk = 0, df2_att = 0;
    size_t df2_gu = 0, df2_mid = 0, df2_kv5 = 0, df2_hsel = 0;
    size_t df2_tk_ids = 0, df2_tk_vals = 0, df2_cand_ids = 0, df2_unary = 0, df2_scores = 0;
    size_t total_bytes = 0;
    uint32_t max_groups_cap = 0;

    void build(uint32_t max_groups, uint32_t m0, uint32_t m1, uint32_t n_mats) {
        size_t off = 0;
        auto alloc = [&](size_t bytes) -> size_t {
            size_t cur = off;
            off = lamq_align_up(off + std::max<size_t>(bytes, 256u), 256u);
            return cur;
        };
        constexpr uint32_t TMAX = 8u;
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
        o_part = alloc(8u * 16u * TMAX * 256u * 4u);
        lse_part = alloc(8u * 16u * TMAX * 4u);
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
        moe_f456_plan = alloc((48u + 12u * 256u) * 4u);
        xr_gu = alloc(TMAX * 2048u * 2u);
        gu_out = alloc(TMAX * 8u * 1024u * 4u);
        xr_dn = alloc(TMAX * 8u * 512u * 2u);
        dn_out = alloc(TMAX * 8u * 2048u * 4u);
        m_out = alloc(TMAX * 2048u * 2u);

        h_final = alloc(TMAX * 2048u * 2u);
        lm_xr = alloc((size_t)std::max<uint32_t>(n_mats, 1u) * TMAX * 2048u * 2u);
        lm_y0 = alloc((size_t)TMAX * std::max<uint32_t>(m0, 1u) * 4u);
        lm_y1 = alloc((size_t)TMAX * std::max<uint32_t>(m1, 1u) * 4u);
        mtp_en = alloc(TMAX * 2048u * 2u);
        mtp_hn = alloc(4u * TMAX * 2048u * 2u);
        mtp_pe = alloc(TMAX * 2048u * 2u);
        mtp_ph = alloc(4u * TMAX * 2048u * 2u);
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
    size_t gdn_qkv_stride = 8u * 8192u * 2u;
    size_t gdn_x_stride = 8u * 8192u * 4u;
    size_t gdn_ab_stride = 8u * 64u * 2u;
    size_t ple_conv_stride = 9u * 8192u * 2u;
    size_t ple_gvn_stride = 8u * 8192u * 2u;
    size_t qsa_ring_stride = 16u * 128u * 2u;
    size_t qsa_ik_stride = 8u * 128u * 2u;
    size_t total_bytes = 0;

    void build(uint32_t n_gdn, uint32_t n_ple, uint32_t n_qsa, uint32_t raw_ring) {
        size_t off = 0;
        auto alloc = [&](size_t bytes) -> size_t {
            size_t cur = off;
            off = lamq_align_up(off + std::max<size_t>(bytes, 256u), 256u);
            return cur;
        };
        qsa_ring_stride = (size_t)std::max<uint32_t>(raw_ring, 8u) * 128u * 2u;
        gdn_prev_conv = alloc((size_t)std::max<uint32_t>(n_gdn, 1u) * gdn_conv_stride);
        gdn_qkv_hist = alloc((size_t)std::max<uint32_t>(n_gdn, 1u) * gdn_qkv_stride);
        gdn_x_hist = alloc((size_t)std::max<uint32_t>(n_gdn, 1u) * gdn_x_stride);
        gdn_ab_hist = alloc((size_t)std::max<uint32_t>(n_gdn, 1u) * gdn_ab_stride);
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
    uint32_t draft_stage_mats = 0;
    uint32_t draft_stage_rows = 0;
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
    bool model_bound = false;
    Q4BoundMTP mtp;
    Q4BoundDF2 df2;

    uint32_t n_layers = 0;
    uint32_t n_gdn = 0, n_qsa = 0, n_ple = 0;
    uint32_t indexer_budget = 2048;
    uint32_t indexer_gs = 4;
    int32_t has_gpu_embed = 0;
    int32_t has_gpu_rows = 0;
    LamqBufRef embed_dense{nil, 0, 0};
    LamqBufRef embed_rows{nil, 0, 0};
    Q4BoundHC final_mixer;
    Q4BoundLMHead lm_head;
    std::vector<Q4BoundLayer> layers;

    Q4ScratchLayout scr;
    Q4RollbackLayout rb;
    id<MTLBuffer> rb_buf = nil;
    size_t rb_cap = 0;
    bool use_serial = false;

    // Reusable per-forward wrapped cache-ref vectors (zero heap alloc/free per token!)
    std::vector<LamqBufRef> c_gdn_conv, c_gdn_rec, c_gdn_alt, c_ple_conv;
    std::vector<LamqBufRef> c_kc, c_ks, c_kb, c_vc, c_vs, c_vb, c_qraw, c_qcmp;

    // Persistent unified-memory I/O staging buffer (zero per-token mx.zeros / mx.eval overhead!)
    id<MTLBuffer> io_buf = nil;
    size_t io_x_off = 0, io_ple_off = 0, io_logits_off = 0, io_wide_off = 0, io_final_off = 0, io_aux_off = 0;
    size_t io_amx_ids_off = 0, io_amx_vals_off = 0, io_amx_pids_off = 0, io_amx_pvals_off = 0;
    size_t io_cap = 0;

    // Cached PSOs for hot dispatch (zero hash-map lookups per layer!)
    id<MTLComputePipelineState> p_q8[8] = {nil}, p_q8_sk[8] = {nil}, p_q6[8] = {nil}, p_q4[8] = {nil};
    id<MTLComputePipelineState> p_bf16[8] = {nil}, p_fp16[8] = {nil}, p_bf12[8] = {nil};
    id<MTLComputePipelineState> p_lm_bf16[8] = {nil}, p_lm_fp16[8] = {nil};
    id<MTLComputePipelineState> p_router_f32[8] = {nil}, p_router_bf16[8] = {nil};
    id<MTLComputePipelineState> p_hc_upmix_q8[8] = {nil};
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
    id<MTLComputePipelineState> p_qsa_dense_sdpa[3] = {nil}, p_qsa_sparse_sdpa[3] = {nil};
    id<MTLComputePipelineState> p_qsa_merge_gate = nil;
    id<MTLComputePipelineState> p_router_top8 = nil, p_router_top8_plan_f456 = nil, p_sh_swiglu = nil, p_moe_reduce = nil;
    id<MTLComputePipelineState> p_moe_plan_f456 = nil;
    id<MTLComputePipelineState> p_moe_gu_t1[3] = {nil}, p_moe_gu_g[3] = {nil};
    id<MTLComputePipelineState> p_moe_dn_t1[3] = {nil}, p_moe_dn_g[3] = {nil};
    id<MTLComputePipelineState> p_lm_scatter = nil, p_copy_strided = nil;
    id<MTLComputePipelineState> p_mtp_pre_norm = nil, p_mtp_fc_add_norm = nil;
    id<MTLComputePipelineState> p_concat_logits = nil, p_top2_prob = nil;

    bool cache_psos() {
        auto get = [&](const char *nm) -> id<MTLComputePipelineState> { return ctx->pso(nm); };
        char buf[64];
        for (uint32_t t = 1; t <= 8; ++t) {
            std::snprintf(buf, sizeof(buf), "lamq_q8_g64_t%u_bf16", t); p_q8[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_q8_g64_sk_t%u_bf16", t); p_q8_sk[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_q6_g64_t%u_bf16", t); p_q6[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_q4_g64_t%u_bf16", t); p_q4[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_bf16_t%u_bf16", t); p_bf16[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_fp16_t%u_bf16", t); p_fp16[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_bf12_t%u_bf16", t); p_bf12[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_bf16_lm_t%u_f32", t); p_lm_bf16[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_fp16_lm_t%u_f32", t); p_lm_fp16[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "q4_router_f32_t%u", t); p_router_f32[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "q4_router_bf16_t%u", t); p_router_bf16[t - 1] = get(buf);
            std::snprintf(buf, sizeof(buf), "q4_hc_up_mix_q8_t%u", t); p_hc_upmix_q8[t - 1] = get(buf);
            if (!p_q8[t - 1] || !p_q8_sk[t - 1] || !p_q6[t - 1] || !p_q4[t - 1] || !p_bf16[t - 1] || !p_fp16[t - 1] ||
                !p_bf12[t - 1] || !p_lm_bf16[t - 1] || !p_lm_fp16[t - 1] || !p_router_f32[t - 1] ||
                !p_router_bf16[t - 1] || !p_hc_upmix_q8[t - 1]) {
                return false;
            }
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
        p_qsa_dense_sdpa[0] = get("q4_qsa_dense_sdpa_splitk_bf16");
        p_qsa_dense_sdpa[1] = get("q4_qsa_dense_sdpa_splitk_q8");
        p_qsa_dense_sdpa[2] = get("q4_qsa_dense_sdpa_splitk_q4");
        p_qsa_sparse_sdpa[0] = get("q4_qsa_sparse_sdpa_splitk_bf16");
        p_qsa_sparse_sdpa[1] = get("q4_qsa_sparse_sdpa_splitk_q8");
        p_qsa_sparse_sdpa[2] = get("q4_qsa_sparse_sdpa_splitk_q4");
        p_qsa_merge_gate = get("q4_qsa_split_merge_gate_bf16");
        p_router_top8 = get("q4_router_top8_256_u32");
        p_router_top8_plan_f456 = get("q4_router_top8_plan_f456");
        p_sh_swiglu = get("q4_shared_swiglu_bf16");
        p_moe_reduce = get("q4_moe_reduce_bf16");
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
        return p_argmax && p_argmax_part && p_argmax_reduce && p_rht2048 && p_rht2048_multi && p_swiglu_rht512 && p_embed_tile && p_ple_gate &&
               p_ple_conv && p_ple_rb && p_ple_conv_tree && p_ple_commit_path && p_hc_group_norm && p_hc_silu_inj && p_hc_inj_only &&
               p_hc_mix && p_hc_combine_norm && p_gdn_pre && p_gdn_conv_rb && p_gdn_step &&
               p_gdn_post && p_gdn_pre_tree && p_gdn_conv_commit_path && p_gdn_step_tree && p_gdn_step_path &&
               p_qsa_prep_q && p_qsa_prep_iq && p_qsa_update_ik && p_qsa_raw_rb &&
               p_qsa_save_ik_tree && p_qsa_commit_ik_path && p_qsa_compact_kv_path &&
               p_qsa_kv_store[0] && p_qsa_kv_store[1] && p_qsa_kv_store[2] &&
               p_qsa_score && p_qsa_topk && p_qsa_dense_sdpa[0] && p_qsa_sparse_sdpa[0] &&
               p_qsa_merge_gate && p_router_top8 && p_router_top8_plan_f456 && p_sh_swiglu && p_moe_reduce &&
               p_moe_plan_f456 && p_moe_gu_t1[0] && p_moe_gu_t1[1] && p_moe_gu_t1[2] &&
               p_moe_gu_g[0] && p_moe_gu_g[1] && p_moe_gu_g[2] &&
               p_moe_dn_t1[0] && p_moe_dn_t1[1] && p_moe_dn_t1[2] &&
               p_moe_dn_g[0] && p_moe_dn_g[1] && p_moe_dn_g[2] &&
               p_lm_scatter && p_copy_strided && p_mtp_pre_norm && p_mtp_fc_add_norm && p_concat_logits && p_top2_prob;
    }

    id<MTLBuffer> ensure_rb(uint32_t raw_ring) {
        rb.build(n_gdn, n_ple, n_qsa, raw_ring);
        const size_t aligned = lamq_align_up(std::max<size_t>(rb.total_bytes, 16384u), 16384u);
        if (rb_buf != nil && rb_cap >= aligned) return rb_buf;
        rb_buf = [ctx->device newBufferWithLength:aligned options:MTLResourceStorageModeShared];
        rb_cap = rb_buf ? aligned : 0;
        return rb_buf;
    }

    id<MTLBuffer> ensure_io(uint32_t vocab_size, uint32_t max_aux_slots = 16u) {
        size_t off = 0;
        auto alloc = [&](size_t bytes) -> size_t {
            size_t cur = off;
            off = lamq_align_up(off + std::max<size_t>(bytes, 256u), 256u);
            return cur;
        };
        io_x_off = alloc(8u * 2048u * 2u);
        io_ple_off = alloc(8u * 2048u * 2u);
        io_wide_off = alloc(8u * 8192u * 2u);
        io_final_off = alloc(8u * 2048u * 2u);
        io_aux_off = alloc((size_t)8u * max_aux_slots * 2048u * 2u);
        io_amx_ids_off = alloc(64u);
        io_amx_vals_off = alloc(64u);
        io_amx_pids_off = alloc(8u * 64u * 4u);
        io_amx_pvals_off = alloc(8u * 64u * 4u);
        io_logits_off = alloc((size_t)8u * std::max<uint32_t>(vocab_size, 1u) * 4u);
        const size_t aligned = lamq_align_up(off, 16384u);
        if (io_buf != nil && io_cap >= aligned) return io_buf;
        io_buf = [ctx->device newBufferWithLength:aligned options:MTLResourceStorageModeShared];
        io_cap = io_buf ? aligned : 0;
        return io_buf;
    }

    Q4BoundLinear bind_linear(const Q4LinearDesc &d, bool fresh = false) {
        Q4BoundLinear b;
        b.kind = d.kind;
        b.M = d.M; b.K = d.K; b.aux = d.aux;
        b.w0 = fresh ? ctx->wrap_fresh(d.w0) : ctx->wrap(d.w0, false);
        b.w1 = fresh ? ctx->wrap_fresh(d.w1) : ctx->wrap(d.w1, false);
        b.w2 = fresh ? ctx->wrap_fresh(d.w2) : ctx->wrap(d.w2, false);
        b.w3 = fresh ? ctx->wrap_fresh(d.w3) : ctx->wrap(d.w3, false);
        return b;
    }

    Q4BoundHC bind_hc(const Q4HCDesc &d, bool fresh = false) {
        Q4BoundHC b;
        b.hc_norm = fresh ? ctx->wrap_fresh(d.hc_norm) : ctx->wrap(d.hc_norm, false);
        b.dn = bind_linear(d.dn, fresh);
        b.up = bind_linear(d.up, fresh);
        b.down_m = d.down_m;
        b.use_combine = d.use_combine;
        b.separate_inject = d.separate_inject;
        if (d.separate_inject) b.block_inject = fresh ? ctx->wrap_fresh(d.block_inject) : ctx->wrap(d.block_inject, false);
        return b;
    }

    bool bind_moe_side(const Q4MoESideDesc &d, Q4BoundMoESide &b, bool fresh = false) {
        b.codes = fresh ? ctx->wrap_fresh(d.codes) : ctx->wrap(d.codes, false);
        b.scales = fresh ? ctx->wrap_fresh(d.scales) : ctx->wrap(d.scales, false);
        b.exp_fid = fresh ? ctx->wrap_fresh(d.exp_fid) : ctx->wrap(d.exp_fid, false);
        b.kern_fid = fresh ? ctx->wrap_fresh(d.kern_fid) : ctx->wrap(d.kern_fid, false);
        b.exp_code_off = fresh ? ctx->wrap_fresh(d.exp_code_off) : ctx->wrap(d.exp_code_off, false);
        b.exp_scale_off = fresh ? ctx->wrap_fresh(d.exp_scale_off) : ctx->wrap(d.exp_scale_off, false);
        for (int i = 0; i < 7; ++i) b.luts[i] = fresh ? ctx->wrap_fresh(d.luts[i]) : ctx->wrap(d.luts[i], false);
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

    void encode_linear(
        id<MTLComputeCommandEncoder> enc,
        const Q4BoundLinear &lin,
        uint32_t T,
        id<MTLBuffer> x_buf, NSUInteger x_off,
        id<MTLBuffer> y_buf, NSUInteger y_off
    ) const {
        const uint32_t ti = T - 1u;
        const NSUInteger ntg = (lin.M + 7u) / 8u;
        Q4Dims dims{T, lin.M, lin.K, lin.aux};
        if (lin.kind == Q4_LIN_Q8 || lin.kind == Q4_LIN_Q6 || lin.kind == Q4_LIN_Q4) {
            const bool use_widek_q8 = (lin.kind == Q4_LIN_Q8 && lin.K >= 4096u && (lin.K & 511u) == 0u && lin.M <= 1024u);
            id<MTLComputePipelineState> st = use_widek_q8 ? p_q8_sk[ti]
                                           : (lin.kind == Q4_LIN_Q8) ? p_q8[ti]
                                           : (lin.kind == Q4_LIN_Q6) ? p_q6[ti] : p_q4[ti];
            [enc setComputePipelineState:st];
            [enc setBuffer:x_buf offset:x_off atIndex:0];
            [enc setBuffer:lin.w0.buf offset:lin.w0.offset atIndex:1];
            [enc setBuffer:lin.w1.buf offset:lin.w1.offset atIndex:2];
            [enc setBuffer:lin.w2.buf offset:lin.w2.offset atIndex:3];
            [enc setBuffer:y_buf offset:y_off atIndex:4];
            [enc setBytes:&dims length:sizeof(dims) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(use_widek_q8 ? ((lin.M + 3u) / 4u) : ntg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (lin.kind == Q4_LIN_BF16 || lin.kind == Q4_LIN_FP16) {
            id<MTLComputePipelineState> st = (lin.kind == Q4_LIN_BF16) ? p_bf16[ti] : p_fp16[ti];
            [enc setComputePipelineState:st];
            [enc setBuffer:x_buf offset:x_off atIndex:0];
            [enc setBuffer:lin.w0.buf offset:lin.w0.offset atIndex:1];
            [enc setBuffer:y_buf offset:y_off atIndex:2];
            [enc setBytes:&dims length:sizeof(dims) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (lin.kind == Q4_LIN_BF12) {
            [enc setComputePipelineState:p_bf12[ti]];
            [enc setBuffer:x_buf offset:x_off atIndex:0];
            [enc setBuffer:lin.w0.buf offset:lin.w0.offset atIndex:1];
            [enc setBuffer:lin.w1.buf offset:lin.w1.offset atIndex:2];
            [enc setBuffer:lin.w2.buf offset:lin.w2.offset atIndex:3];
            [enc setBuffer:lin.w3.buf offset:lin.w3.offset atIndex:4];
            [enc setBuffer:y_buf offset:y_off atIndex:5];
            [enc setBytes:&dims length:sizeof(dims) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    void encode_hc(
        id<MTLComputeCommandEncoder> enc,
        const Q4BoundHC &hc,
        uint32_t T,
        id<MTLBuffer> sb,
        NSUInteger h_norm_off,
        NSUInteger out_mixed_off,
        NSUInteger out_inj_off
    ) const {
        // Step 1: down (+ fused or separate block_inject concurrently!)
        encode_linear(enc, hc.dn, T, sb, h_norm_off, sb, scr.hc_dn);
        if (hc.use_combine && hc.separate_inject) {
            Q4Dims d{T, 4u, 8192u, 0u};
            [enc setComputePipelineState:p_bf16[T - 1u]];
            [enc setBuffer:sb offset:h_norm_off atIndex:0];
            [enc setBuffer:hc.block_inject.buf offset:hc.block_inject.offset atIndex:1];
            [enc setBuffer:sb offset:scr.hc_inj_raw atIndex:2];
            [enc setBytes:&d length:sizeof(d) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        if (!use_serial) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Fast fused path: silu + up_q8 [8192, 256] + sigmoid*h_norm mix in ONE launch (0 hc_up DRAM traffic, 160 fewer barriers!)
        if (hc.up.kind == Q4_LIN_Q8 && hc.down_m == 256u && hc.up.M == 8192u && hc.up.K == 256u && !hc.separate_inject) {
            Q4Dims cfg{hc.dn.M, hc.use_combine, 0u, 0u};
            [enc setComputePipelineState:p_hc_upmix_q8[T - 1u]];
            [enc setBuffer:sb offset:scr.hc_dn atIndex:0];
            [enc setBuffer:hc.up.w0.buf offset:hc.up.w0.offset atIndex:1];
            [enc setBuffer:hc.up.w1.buf offset:hc.up.w1.offset atIndex:2];
            [enc setBuffer:hc.up.w2.buf offset:hc.up.w2.offset atIndex:3];
            [enc setBuffer:sb offset:h_norm_off atIndex:4];
            [enc setBuffer:sb offset:out_mixed_off atIndex:5];
            [enc setBuffer:sb offset:out_inj_off atIndex:6];
            [enc setBytes:&cfg length:sizeof(cfg) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }

        // Generic fallback (e.g., final_mixer BF16 or Q6 HC)

        // Step 2: silu(dn * 0.25) (+ inj = 2*sigmoid(raw * 0.25))
        {
            const uint32_t fused_comb = (hc.use_combine && !hc.separate_inject) ? 1u : 0u;
            Q4Dims d{T, hc.down_m, hc.dn.M, fused_comb};
            [enc setComputePipelineState:p_hc_silu_inj];
            [enc setBuffer:sb offset:scr.hc_dn atIndex:0];
            [enc setBuffer:sb offset:scr.hc_mix atIndex:1];
            [enc setBuffer:sb offset:out_inj_off atIndex:2];
            [enc setBytes:&d length:sizeof(d) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (hc.use_combine && hc.separate_inject) {
            Q4Dims d{T * 4u, 0u, 0u, 0u};
            [enc setComputePipelineState:p_hc_inj_only];
            [enc setBuffer:sb offset:scr.hc_inj_raw atIndex:0];
            [enc setBuffer:sb offset:out_inj_off atIndex:1];
            [enc setBytes:&d length:sizeof(d) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        if (!use_serial) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Step 3: up projection
        encode_linear(enc, hc.up, T, sb, scr.hc_mix, sb, scr.hc_up);
        if (!use_serial) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Step 4: mix
        {
            Q4Dims d{T, 0u, 0u, 0u};
            [enc setComputePipelineState:p_hc_mix];
            [enc setBuffer:sb offset:scr.hc_up atIndex:0];
            [enc setBuffer:sb offset:h_norm_off atIndex:1];
            [enc setBuffer:sb offset:out_mixed_off atIndex:2];
            [enc setBytes:&d length:sizeof(d) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T * 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    void encode_moe_f456(
        id<MTLComputeCommandEncoder> enc,
        const Q4BoundMoESide &side,
        uint32_t T,
        bool is_gu,
        id<MTLBuffer> sb,
        NSUInteger x_off,
        NSUInteger y_off
    ) const {
        const uint32_t slot_base = is_gu ? 0u : 3u;
        bool dispatched_any = false;
        for (uint32_t k = 0u; k < 3u; ++k) {
            if ((side.f456_mask & (1u << k)) == 0u) continue;
            // Barrier between formats keeps Apple M6 cluster L1 <= 128 KiB (avoids 256 KiB cliff!).
            if (dispatched_any && !use_serial) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            // Single-slot (cnt==1) zero-spill kernel
            const uint32_t s1 = slot_base + k;
            [enc setComputePipelineState:(is_gu ? p_moe_gu_t1[k] : p_moe_dn_t1[k])];
            [enc setBuffer:sb offset:x_off atIndex:0];
            [enc setBuffer:side.codes.buf offset:side.codes.offset atIndex:1];
            [enc setBuffer:side.scales.buf offset:side.scales.offset atIndex:2];
            [enc setBuffer:side.exp_code_off.buf offset:side.exp_code_off.offset atIndex:3];
            [enc setBuffer:side.exp_scale_off.buf offset:side.exp_scale_off.offset atIndex:4];
            [enc setBuffer:side.luts[4u + k].buf offset:side.luts[4u + k].offset atIndex:5];
            [enc setBuffer:sb offset:(scr.moe_f456_plan + 192u + (NSUInteger)s1 * 1024u) atIndex:6];
            [enc setBuffer:sb offset:y_off atIndex:7];
            [enc dispatchThreadgroupsWithIndirectBuffer:sb indirectBufferOffset:(scr.moe_f456_plan + (NSUInteger)s1 * 16u) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            // Multi-slot (cnt>=2) zero-spill kernel runs CONCURRENTLY with cnt==1 on the SAME format's 128 KiB LUT!
            if (T > 1u) {
                const uint32_t sm = 6u + s1;
                [enc setComputePipelineState:(is_gu ? p_moe_gu_g[k] : p_moe_dn_g[k])];
                [enc setBuffer:sb offset:(scr.moe_f456_plan + 192u + (NSUInteger)sm * 1024u) atIndex:6];
                [enc dispatchThreadgroupsWithIndirectBuffer:sb indirectBufferOffset:(scr.moe_f456_plan + (NSUInteger)sm * 16u) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            dispatched_any = true;
        }
    }

    void encode_moe_side(
        id<MTLComputeCommandEncoder> enc,
        const Q4BoundMoESide &side,
        uint32_t T,
        uint32_t x_div,
        id<MTLBuffer> sb,
        NSUInteger x_off,
        NSUInteger eids_or_plan_off,
        NSUInteger y_off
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
            meta[3] = 1u + side.plan_cap;
        }
        [enc setComputePipelineState:st];
        [enc setBuffer:sb offset:x_off atIndex:0];
        [enc setBuffer:side.codes.buf offset:side.codes.offset atIndex:1];
        [enc setBuffer:side.scales.buf offset:side.scales.offset atIndex:2];
        [enc setBuffer:side.kern_fid.buf offset:side.kern_fid.offset atIndex:3];
        [enc setBuffer:side.exp_code_off.buf offset:side.exp_code_off.offset atIndex:4];
        [enc setBuffer:side.exp_scale_off.buf offset:side.exp_scale_off.offset atIndex:5];
        for (int i = 0; i < 7; ++i) {
            [enc setBuffer:side.luts[i].buf offset:side.luts[i].offset atIndex:(NSUInteger)(6 + i)];
        }
        [enc setBuffer:sb offset:eids_or_plan_off atIndex:13];
        [enc setBytes:meta length:sizeof(meta) atIndex:14];
        [enc setBuffer:sb offset:y_off atIndex:15];
        [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(sg * 32u, 1, 1)];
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
        eng->rb_buf = nil;
        eng->io_buf = nil;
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
            if ((desc->n_layers > 0u || has_kn) && !bh.stage_pso[i]) return -3;
        }
        if (!bh.b0_dense.buf || !bh.codes.buf || !bh.inv_perm.buf) return -4;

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
                bl.qsa_kv_idx_w = eng->ctx->wrap(ld.qsa_kv_idx_w, false);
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
            bl.dn_s_in_all = eng->ctx->wrap(ld.dn_s_in_all, false);
            if (!eng->bind_moe_side(ld.gu_side, bl.gu_side)) return -5;
            if (!eng->bind_moe_side(ld.dn_side, bl.dn_side)) return -6;
        }
        eng->scr.build(2048u, bh.m0, bh.m1, bh.n_mats);
        if (!eng->ctx->ensure_scratch(eng->scr.total_bytes)) return -7;
        if (!eng->ensure_io(bh.vocab_size)) return -8;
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
    if (!eng || !eng->io_buf) return nullptr;
    if (n_slots > 16u) eng->ensure_io(eng->lm_head.vocab_size, n_slots);
    return (uint8_t *)[eng->io_buf contents] + eng->io_aux_off;
}

int q4_engine_forward(Q4NativeEngine *eng, const Q4CacheDesc *cache, Q4ForwardArgs *args) {
    if (!eng || !eng->model_bound || eng->n_layers == 0u || !cache || !args) return -1;
    const uint32_t T = args->T;
    if (T == 0u || T > 8u) return -2;
    const int kv_idx_mode = (cache->kv_bits == 0u) ? 0 : (cache->kv_bits == 8u ? 1 : (cache->kv_bits == 4u ? 2 : -1));
    if (kv_idx_mode < 0) return -3;

    @autoreleasepool {
        const uint32_t start_pos = args->start_pos;
        const uint32_t end_pos = start_pos + T;
        const bool is_tree = (args->tree_mode != 0u);
        const bool need_rb = (args->record_hist != 0u) || is_tree;
        uint32_t max_depth = T - 1u;
        if (is_tree) {
            max_depth = 0u;
            for (uint32_t t = 0u; t < T; ++t) {
                const uint32_t d = (args->tree_depths_packed >> (t * 4u)) & 15u;
                if (d > max_depth) max_depth = d;
            }
        }
        const uint32_t n_groups = is_tree ? (start_pos / eng->indexer_gs) : (end_pos / eng->indexer_gs);
        if (n_groups > eng->scr.max_groups_cap) {
            const uint32_t new_g = std::max<uint32_t>(n_groups, eng->scr.max_groups_cap * 2u);
            eng->scr.build(new_g, eng->lm_head.m0, eng->lm_head.m1, eng->lm_head.n_mats);
        }
        id<MTLBuffer> sb = eng->ctx->ensure_scratch(eng->scr.total_bytes);
        if (!sb) return -4;

        id<MTLBuffer> rb_buf = nil;
        if (need_rb) {
            rb_buf = eng->ensure_rb(cache->raw_ring);
            if (!rb_buf) return -5;
        }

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
        LamqBufRef b_ple{sb, 0, 0};
        if (eng->n_ple > 0u) {
            if (args->ple_emb_cpu != nullptr) {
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
                if (args->record_hist != 0u && !is_tree) {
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
        }
        uint32_t aux_cur_slot = 0u;

        // ====================================================================
        // PIPELINED 2-CB DISPATCH: commit Layers 0..2 early (~0.08 ms CPU encode)
        // so the GPU starts immediately while CPU encodes Layers 3..39 + LM head!
        // ====================================================================
        id<MTLCommandBuffer> cb_first = [eng->ctx->queue commandBuffer];
        id<MTLCommandBuffer> cb = cb_first;
        id<MTLComputeCommandEncoder> enc = eng->use_serial
            ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial]
            : [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        auto barrier = [&]() {
            if (!eng->use_serial) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        };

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
            [enc setComputePipelineState:eng->p_embed_tile];
            [enc setBuffer:b_xemb.buf offset:b_xemb.offset atIndex:0];
            [enc setBuffer:(eng->embed_dense.buf ? eng->embed_dense.buf : sb)
                    offset:(eng->embed_dense.buf ? eng->embed_dense.offset : 0) atIndex:1];
            [enc setBuffer:(eng->embed_rows.buf ? eng->embed_rows.buf : sb)
                    offset:(eng->embed_rows.buf ? eng->embed_rows.offset : 0) atIndex:2];
            [enc setBytes:args->token_ids length:sizeof(args->token_ids) atIndex:3];
            [enc setBuffer:eng->layers[0].attn_hc.hc_norm.buf offset:eng->layers[0].attn_hc.hc_norm.offset atIndex:4];
            [enc setBuffer:sb offset:h_cur_off atIndex:5];
            [enc setBuffer:sb offset:eng->scr.h_norm atIndex:6];
            [enc setBytes:&cfg length:sizeof(cfg) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(T * 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }
        bool h_norm_valid = !l0_has_ple;

        // 1..40: Decoder Layers
        for (uint32_t li = 0; li < eng->n_layers; ++li) {
            const auto &bl = eng->layers[li];

            // --- Optional PLE (Layer 1) ---
            if (bl.has_ple) {
                // Concurrent ple_key_proj + ple_val_proj!
                eng->encode_linear(enc, bl.ple_key_proj, T, b_ple.buf, b_ple.offset, sb, eng->scr.ple_k);
                eng->encode_linear(enc, bl.ple_val_proj, T, b_ple.buf, b_ple.offset, sb, eng->scr.ple_v);
                barrier();

                const bool rec = need_rb;
                id<MTLBuffer> gvn_buf = rec ? rb_buf : sb;
                NSUInteger gvn_off = rec ? (eng->rb.ple_gvn_hist + (size_t)bl.ple_slot * eng->rb.ple_gvn_stride)
                                         : eng->scr.ple_gvn;
                {
                    Q4Dims cfg{T, 0u, 0u, 0u};
                    [enc setComputePipelineState:eng->p_ple_gate];
                    [enc setBuffer:sb offset:eng->scr.ple_k atIndex:0];
                    [enc setBuffer:sb offset:h_cur_off atIndex:1];
                    [enc setBuffer:sb offset:eng->scr.ple_v atIndex:2];
                    [enc setBuffer:bl.ple_norm_key.buf offset:bl.ple_norm_key.offset atIndex:3];
                    [enc setBuffer:bl.ple_norm_query.buf offset:bl.ple_norm_query.offset atIndex:4];
                    [enc setBuffer:bl.ple_norm_conv.buf offset:bl.ple_norm_conv.offset atIndex:5];
                    [enc setBuffer:sb offset:eng->scr.ple_gv atIndex:6];
                    [enc setBuffer:gvn_buf offset:gvn_off atIndex:7];
                    [enc setBytes:&cfg length:sizeof(cfg) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(T * 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                }
                if (is_tree) {
                    int32_t pmeta[9];
                    pmeta[0] = (int32_t)T;
                    for (uint32_t u = 0u; u < 8u; ++u) pmeta[1u + u] = args->tree_parents[u];
                    NSUInteger prev_off = eng->rb.ple_prev_conv + (size_t)bl.ple_slot * eng->rb.ple_conv_stride;
                    [enc setComputePipelineState:eng->p_ple_conv_tree];
                    [enc setBuffer:sb offset:eng->scr.ple_gv atIndex:0];
                    [enc setBuffer:gvn_buf offset:gvn_off atIndex:1];
                    [enc setBuffer:bl.ple_conv_w.buf offset:bl.ple_conv_w.offset atIndex:2];
                    [enc setBuffer:c_ple_conv[li].buf offset:c_ple_conv[li].offset atIndex:3];
                    [enc setBuffer:sb offset:h_cur_off atIndex:4];
                    [enc setBuffer:rb_buf offset:prev_off atIndex:5];
                    [enc setBytes:pmeta length:sizeof(pmeta) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                } else {
                    Q4Dims cfg{T, rec ? 1u : 0u, 0u, 0u};
                    id<MTLBuffer> prev_buf = rec ? rb_buf : sb;
                    NSUInteger prev_off = rec ? (eng->rb.ple_prev_conv + (size_t)bl.ple_slot * eng->rb.ple_conv_stride) : 0u;
                    [enc setComputePipelineState:eng->p_ple_conv];
                    [enc setBuffer:sb offset:eng->scr.ple_gv atIndex:0];
                    [enc setBuffer:gvn_buf offset:gvn_off atIndex:1];
                    [enc setBuffer:bl.ple_conv_w.buf offset:bl.ple_conv_w.offset atIndex:2];
                    [enc setBuffer:c_ple_conv[li].buf offset:c_ple_conv[li].offset atIndex:3];
                    [enc setBuffer:sb offset:h_cur_off atIndex:4];
                    [enc setBuffer:prev_buf offset:prev_off atIndex:5];
                    [enc setBytes:&cfg length:sizeof(cfg) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                }
                h_norm_valid = false;
            }

            if (!h_norm_valid) {
                Q4Dims cfg{T, 0u, 0u, 0u};
                [enc setComputePipelineState:eng->p_hc_group_norm];
                [enc setBuffer:sb offset:h_cur_off atIndex:0];
                [enc setBuffer:bl.attn_hc.hc_norm.buf offset:bl.attn_hc.hc_norm.offset atIndex:1];
                [enc setBuffer:sb offset:eng->scr.h_norm atIndex:2];
                [enc setBytes:&cfg length:sizeof(cfg) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(T * 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
                h_norm_valid = true;
            }

            // --- Attention HC Mixer -> h_in[T, 2048], hc_inj[T, 4] ---
            eng->encode_hc(enc, bl.attn_hc, T, sb, eng->scr.h_norm, eng->scr.h_in, eng->scr.hc_inj);
            barrier();

            // Optional DFlash2 aux hidden capture (runs concurrently with attention projections!)
            if (b_aux.buf != nil && li < 64u && ((args->aux_capture_mask >> li) & 1ULL)) {
                Q4Dims cfg{T, 2048u, aux_total_slots * 2048u, aux_cur_slot * 2048u};
                [enc setComputePipelineState:eng->p_copy_strided];
                [enc setBuffer:sb offset:eng->scr.h_in atIndex:0];
                [enc setBuffer:b_aux.buf offset:b_aux.offset atIndex:1];
                [enc setBytes:&cfg length:sizeof(cfg) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(8, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                aux_cur_slot++;
            }

            // --- Attention Block: GDN OR QSA ---
            if (!bl.is_full_attn) {
                const bool rec = need_rb;
                id<MTLBuffer> ab_buf = rec ? rb_buf : sb;
                NSUInteger ab_off = rec ? (eng->rb.gdn_ab_hist + (size_t)bl.gdn_slot * eng->rb.gdn_ab_stride) : eng->scr.ab;
                id<MTLBuffer> xg_buf = rec ? rb_buf : sb;
                NSUInteger xg_off = rec ? (eng->rb.gdn_x_hist + (size_t)bl.gdn_slot * eng->rb.gdn_x_stride) : eng->scr.x_gdn;

                // Concurrent qkvz_fused + in_proj_ab!
                eng->encode_linear(enc, bl.gdn_qkvz, T, sb, eng->scr.h_in, sb, eng->scr.qkvz);
                {
                    Q4Dims d{T, 64u, 2048u, 0u};
                    [enc setComputePipelineState:eng->p_bf16[T - 1u]];
                    [enc setBuffer:sb offset:eng->scr.h_in atIndex:0];
                    [enc setBuffer:bl.gdn_in_proj_ab.buf offset:bl.gdn_in_proj_ab.offset atIndex:1];
                    [enc setBuffer:ab_buf offset:ab_off atIndex:2];
                    [enc setBytes:&d length:sizeof(d) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                barrier();

                // GDN pre-conv + Q/K L2 norm + recurrence (linear OR DFS-preorder tree!)
                if (is_tree) {
                    int32_t gmeta[26];
                    gmeta[0] = (int32_t)T;
                    gmeta[1] = (int32_t)bl.gdn_qkvz.M;
                    for (uint32_t k = 0u; k < 24u; ++k) gmeta[2u + k] = args->tree_gdn_anc[k];
                    NSUInteger prev_c_off = eng->rb.gdn_prev_conv + (size_t)bl.gdn_slot * eng->rb.gdn_conv_stride;
                    NSUInteger qkv_h_off = eng->rb.gdn_qkv_hist + (size_t)bl.gdn_slot * eng->rb.gdn_qkv_stride;
                    [enc setComputePipelineState:eng->p_gdn_pre_tree];
                    [enc setBuffer:sb offset:eng->scr.qkvz atIndex:0];
                    [enc setBuffer:c_gdn_conv[li].buf offset:c_gdn_conv[li].offset atIndex:1];
                    [enc setBuffer:bl.gdn_conv_w.buf offset:bl.gdn_conv_w.offset atIndex:2];
                    [enc setBuffer:xg_buf offset:xg_off atIndex:3];
                    [enc setBuffer:rb_buf offset:prev_c_off atIndex:4];
                    [enc setBuffer:rb_buf offset:qkv_h_off atIndex:5];
                    [enc setBytes:gmeta length:sizeof(gmeta) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    barrier();

                    int32_t smeta[17];
                    smeta[0] = (int32_t)T;
                    for (uint32_t u = 0u; u < 8u; ++u) {
                        smeta[1u + u] = args->tree_parents[u];
                        smeta[9u + u] = (int32_t)args->tree_child_counts[u];
                    }
                    [enc setComputePipelineState:eng->p_gdn_step_tree];
                    [enc setBuffer:xg_buf offset:xg_off atIndex:0];
                    [enc setBuffer:ab_buf offset:ab_off atIndex:1];
                    [enc setBuffer:bl.gdn_A_exp_neg.buf offset:bl.gdn_A_exp_neg.offset atIndex:2];
                    [enc setBuffer:bl.gdn_dt_bias.buf offset:bl.gdn_dt_bias.offset atIndex:3];
                    [enc setBuffer:c_gdn_rec[li].buf offset:c_gdn_rec[li].offset atIndex:4];
                    [enc setBuffer:sb offset:eng->scr.y_gdn atIndex:5];
                    [enc setBytes:smeta length:sizeof(smeta) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 16, 32) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                    barrier();
                } else {
                    {
                        Q4Dims cfg{T, bl.gdn_qkvz.M, rec ? 1u : 0u, 0u};
                        id<MTLBuffer> prev_buf = rec ? rb_buf : sb;
                        NSUInteger prev_c_off = rec ? (eng->rb.gdn_prev_conv + (size_t)bl.gdn_slot * eng->rb.gdn_conv_stride) : 0u;
                        NSUInteger qkv_h_off = rec ? (eng->rb.gdn_qkv_hist + (size_t)bl.gdn_slot * eng->rb.gdn_qkv_stride) : 0u;
                        [enc setComputePipelineState:eng->p_gdn_pre];
                        [enc setBuffer:sb offset:eng->scr.qkvz atIndex:0];
                        [enc setBuffer:c_gdn_conv[li].buf offset:c_gdn_conv[li].offset atIndex:1];
                        [enc setBuffer:bl.gdn_conv_w.buf offset:bl.gdn_conv_w.offset atIndex:2];
                        [enc setBuffer:xg_buf offset:xg_off atIndex:3];
                        [enc setBuffer:prev_buf offset:prev_c_off atIndex:4];
                        [enc setBuffer:prev_buf offset:qkv_h_off atIndex:5];
                        [enc setBytes:&cfg length:sizeof(cfg) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        barrier();
                    }
                    {
                        Q4Dims cfg{T, 0u, 0u, 0u};
                        [enc setComputePipelineState:eng->p_gdn_step];
                        [enc setBuffer:xg_buf offset:xg_off atIndex:0];
                        [enc setBuffer:ab_buf offset:ab_off atIndex:1];
                        [enc setBuffer:bl.gdn_A_exp_neg.buf offset:bl.gdn_A_exp_neg.offset atIndex:2];
                        [enc setBuffer:bl.gdn_dt_bias.buf offset:bl.gdn_dt_bias.offset atIndex:3];
                        [enc setBuffer:c_gdn_rec[li].buf offset:c_gdn_rec[li].offset atIndex:4];
                        [enc setBuffer:sb offset:eng->scr.y_gdn atIndex:5];
                        [enc setBuffer:c_gdn_alt[li].buf offset:c_gdn_alt[li].offset atIndex:6];
                        [enc setBytes:&cfg length:sizeof(cfg) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 16, 32) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                        barrier();
                    }
                }

                // GDN post-norm + sigmoid/silu gate
                {
                    Q4Dims cfg{T, bl.gdn_qkvz.M, 8192u, (uint32_t)bl.gdn_gate_sigmoid};
                    [enc setComputePipelineState:eng->p_gdn_post];
                    [enc setBuffer:sb offset:eng->scr.y_gdn atIndex:0];
                    [enc setBuffer:sb offset:eng->scr.qkvz atIndex:1];
                    [enc setBuffer:bl.gdn_norm_w.buf offset:bl.gdn_norm_w.offset atIndex:2];
                    [enc setBuffer:sb offset:eng->scr.core atIndex:3];
                    [enc setBytes:&cfg length:sizeof(cfg) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(T * 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    barrier();
                }

                // GDN out_proj
                eng->encode_linear(enc, bl.gdn_out_proj, T, sb, eng->scr.core, sb, eng->scr.a_out);
                barrier();
            } else {
                const bool rec = need_rb;
                const uint32_t depths_pk = is_tree ? args->tree_depths_packed : 0u;
                // Concurrent q_proj + kv_idx_w!
                eng->encode_linear(enc, bl.qsa_q_proj, T, sb, eng->scr.h_in, sb, eng->scr.q_raw);
                {
                    Q4Dims d{T, 1664u, 2048u, 0u};
                    [enc setComputePipelineState:eng->p_bf16[T - 1u]];
                    [enc setBuffer:sb offset:eng->scr.h_in atIndex:0];
                    [enc setBuffer:bl.qsa_kv_idx_w.buf offset:bl.qsa_kv_idx_w.offset atIndex:1];
                    [enc setBuffer:sb offset:eng->scr.kv_idx atIndex:2];
                    [enc setBytes:&d length:sizeof(d) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((1664u + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                barrier();

                // Concurrent Q prep + KV prep/store + IQ prep + IK ring/pool update (or save_ik_tree)!
                {
                    Q4Dims cfg{T, start_pos, depths_pk, 0u};
                    [enc setComputePipelineState:eng->p_qsa_prep_q];
                    [enc setBuffer:sb offset:eng->scr.q_raw atIndex:0];
                    [enc setBuffer:bl.qsa_q_norm.buf offset:bl.qsa_q_norm.offset atIndex:1];
                    [enc setBuffer:b_cos.buf offset:b_cos.offset atIndex:2];
                    [enc setBuffer:b_sin.buf offset:b_sin.offset atIndex:3];
                    [enc setBuffer:sb offset:eng->scr.q_rot atIndex:4];
                    [enc setBuffer:sb offset:eng->scr.gate atIndex:5];
                    [enc setBytes:&cfg length:sizeof(cfg) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(T * 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                {
                    uint32_t kv_meta[5] = {T, start_pos, start_pos, cache->cap, depths_pk};
                    [enc setComputePipelineState:eng->p_qsa_kv_store[kv_idx_mode]];
                    [enc setBuffer:sb offset:eng->scr.kv_idx atIndex:0];
                    [enc setBuffer:bl.qsa_k_norm.buf offset:bl.qsa_k_norm.offset atIndex:1];
                    [enc setBuffer:b_cos.buf offset:b_cos.offset atIndex:2];
                    [enc setBuffer:b_sin.buf offset:b_sin.offset atIndex:3];
                    [enc setBuffer:c_kc[li].buf offset:c_kc[li].offset atIndex:4];
                    [enc setBuffer:c_ks[li].buf offset:c_ks[li].offset atIndex:5];
                    [enc setBuffer:c_kb[li].buf offset:c_kb[li].offset atIndex:6];
                    [enc setBuffer:c_vc[li].buf offset:c_vc[li].offset atIndex:7];
                    [enc setBuffer:c_vs[li].buf offset:c_vs[li].offset atIndex:8];
                    [enc setBuffer:c_vb[li].buf offset:c_vb[li].offset atIndex:9];
                    [enc setBytes:kv_meta length:sizeof(kv_meta) atIndex:10];
                    [enc dispatchThreadgroups:MTLSizeMake(T * 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                {
                    Q4Dims cfg{T, start_pos, depths_pk, 0u};
                    [enc setComputePipelineState:eng->p_qsa_prep_iq];
                    [enc setBuffer:sb offset:eng->scr.kv_idx atIndex:0];
                    [enc setBuffer:bl.qsa_idx_q_norm.buf offset:bl.qsa_idx_q_norm.offset atIndex:1];
                    [enc setBuffer:b_cos.buf offset:b_cos.offset atIndex:2];
                    [enc setBuffer:b_sin.buf offset:b_sin.offset atIndex:3];
                    [enc setBuffer:sb offset:eng->scr.iq_rot atIndex:4];
                    [enc setBytes:&cfg length:sizeof(cfg) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(T * 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                if (is_tree) {
                    Q4Dims cfg{T, 0u, 0u, 0u};
                    NSUInteger ik_off = eng->rb.qsa_ik_hist + (size_t)bl.qsa_slot * eng->rb.qsa_ik_stride;
                    [enc setComputePipelineState:eng->p_qsa_save_ik_tree];
                    [enc setBuffer:sb offset:eng->scr.kv_idx atIndex:0];
                    [enc setBuffer:rb_buf offset:ik_off atIndex:1];
                    [enc setBytes:&cfg length:sizeof(cfg) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    uint32_t meta[6] = {T, start_pos, cache->raw_ring, rec ? 1u : 0u, 0u, 128u};
                    id<MTLBuffer> prev_buf = rec ? rb_buf : sb;
                    NSUInteger pr_off = rec ? (eng->rb.qsa_prev_ring + (size_t)bl.qsa_slot * eng->rb.qsa_ring_stride) : 0u;
                    NSUInteger ik_off = rec ? (eng->rb.qsa_ik_hist + (size_t)bl.qsa_slot * eng->rb.qsa_ik_stride) : 0u;
                    [enc setComputePipelineState:eng->p_qsa_update_ik];
                    [enc setBuffer:sb offset:eng->scr.kv_idx atIndex:0];
                    [enc setBuffer:bl.qsa_idx_k_norm.buf offset:bl.qsa_idx_k_norm.offset atIndex:1];
                    [enc setBuffer:b_cos.buf offset:b_cos.offset atIndex:2];
                    [enc setBuffer:b_sin.buf offset:b_sin.offset atIndex:3];
                    [enc setBuffer:c_qraw[li].buf offset:c_qraw[li].offset atIndex:4];
                    [enc setBuffer:c_qcmp[li].buf offset:c_qcmp[li].offset atIndex:5];
                    [enc setBuffer:prev_buf offset:pr_off atIndex:6];
                    [enc setBuffer:prev_buf offset:ik_off atIndex:7];
                    [enc setBytes:meta length:sizeof(meta) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                barrier();

                const uint32_t max_end = is_tree ? (start_pos + max_depth + 1u) : end_pos;
                const bool is_sparse = (max_end > eng->indexer_budget) && (n_groups > 0u);
                const uint32_t keep = std::min<uint32_t>(eng->indexer_budget / eng->indexer_gs, n_groups);
                if (is_sparse) {
                    // Indexer score + 1-launch exact radix top-K
                    {
                        Q4Dims cfg{T, start_pos, n_groups, is_tree ? 1u : 0u};
                        [enc setComputePipelineState:eng->p_qsa_score];
                        [enc setBuffer:sb offset:eng->scr.iq_rot atIndex:0];
                        [enc setBuffer:c_qcmp[li].buf offset:c_qcmp[li].offset atIndex:1];
                        [enc setBuffer:sb offset:eng->scr.qsa_scores atIndex:2];
                        [enc setBytes:&cfg length:sizeof(cfg) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((n_groups + 31u) / 32u, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        barrier();
                    }
                    {
                        Q4Dims cfg{T, n_groups, keep, 0u};
                        [enc setComputePipelineState:eng->p_qsa_topk];
                        [enc setBuffer:sb offset:eng->scr.qsa_scores atIndex:0];
                        [enc setBuffer:sb offset:eng->scr.group_ids atIndex:1];
                        [enc setBytes:&cfg length:sizeof(cfg) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        barrier();
                    }
                }

                // Split-K SDPA (dense or sparse, sequential or tree-masked!)
                {
                    constexpr uint32_t N_SPLITS = 8u;
                    uint32_t meta[8] = {
                        T, start_pos, cache->cap, N_SPLITS, keep,
                        is_tree ? args->tree_anc_lo : 0u,
                        is_tree ? args->tree_anc_hi : 0u,
                        is_tree ? 1u : 0u
                    };
                    id<MTLComputePipelineState> sdpa_st = is_sparse
                        ? eng->p_qsa_sparse_sdpa[kv_idx_mode]
                        : eng->p_qsa_dense_sdpa[kv_idx_mode];
                    [enc setComputePipelineState:sdpa_st];
                    [enc setBuffer:sb offset:eng->scr.q_rot atIndex:0];
                    [enc setBuffer:c_kc[li].buf offset:c_kc[li].offset atIndex:1];
                    [enc setBuffer:c_ks[li].buf offset:c_ks[li].offset atIndex:2];
                    [enc setBuffer:c_kb[li].buf offset:c_kb[li].offset atIndex:3];
                    [enc setBuffer:c_vc[li].buf offset:c_vc[li].offset atIndex:4];
                    [enc setBuffer:c_vs[li].buf offset:c_vs[li].offset atIndex:5];
                    [enc setBuffer:c_vb[li].buf offset:c_vb[li].offset atIndex:6];
                    [enc setBuffer:sb offset:eng->scr.group_ids atIndex:7];
                    [enc setBuffer:sb offset:eng->scr.o_part atIndex:8];
                    [enc setBuffer:sb offset:eng->scr.lse_part atIndex:9];
                    [enc setBytes:meta length:sizeof(meta) atIndex:10];
                    [enc dispatchThreadgroups:MTLSizeMake(1, T * 2u, N_SPLITS) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                }

                // Merge splits + sigmoid gate -> attn_gated[T, 4096]
                {
                    Q4Dims cfg{T, 8u, 0u, 0u};
                    [enc setComputePipelineState:eng->p_qsa_merge_gate];
                    [enc setBuffer:sb offset:eng->scr.o_part atIndex:0];
                    [enc setBuffer:sb offset:eng->scr.lse_part atIndex:1];
                    [enc setBuffer:sb offset:eng->scr.gate atIndex:2];
                    [enc setBuffer:sb offset:eng->scr.attn_gated atIndex:3];
                    [enc setBytes:&cfg length:sizeof(cfg) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(T * 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                }

                // QSA o_proj
                eng->encode_linear(enc, bl.qsa_o_proj, T, sb, eng->scr.attn_gated, sb, eng->scr.a_out);
                barrier();
            }

            // --- Post-Attention HC Combine + Fused MLP hc_norm ---
            {
                Q4Dims cfg{T, 1u, 0u, 0u};
                [enc setComputePipelineState:eng->p_hc_combine_norm];
                [enc setBuffer:sb offset:h_cur_off atIndex:0];
                [enc setBuffer:sb offset:eng->scr.a_out atIndex:1];
                [enc setBuffer:sb offset:eng->scr.hc_inj atIndex:2];
                [enc setBuffer:bl.mlp_hc.hc_norm.buf offset:bl.mlp_hc.hc_norm.offset atIndex:3];
                [enc setBuffer:sb offset:h_nxt_off atIndex:4];
                [enc setBuffer:sb offset:eng->scr.h_norm atIndex:5];
                [enc setBytes:&cfg length:sizeof(cfg) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(T * 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
                std::swap(h_cur_off, h_nxt_off);
            }

            // --- MLP HC Mixer -> h_in[T, 2048], hc_inj[T, 4] ---
            eng->encode_hc(enc, bl.mlp_hc, T, sb, eng->scr.h_norm, eng->scr.h_in, eng->scr.hc_inj);
            barrier();

            // --- 256-Expert MoE + Shared Expert (4-way hardware concurrency!) ---
            // Wave 1 (ALL 4 CONCURRENT on h_in!): sh_gu + sh_gate + router + rht2048(gu)
            eng->encode_linear(enc, bl.sh_gu, T, sb, eng->scr.h_in, sb, eng->scr.sh_gu);
            {
                Q4Dims d{T, 1u, 2048u, 0u};
                [enc setComputePipelineState:eng->p_bf16[T - 1u]];
                [enc setBuffer:sb offset:eng->scr.h_in atIndex:0];
                [enc setBuffer:bl.sh_gate_w.buf offset:bl.sh_gate_w.offset atIndex:1];
                [enc setBuffer:sb offset:eng->scr.sh_gate atIndex:2];
                [enc setBytes:&d length:sizeof(d) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            {
                id<MTLComputePipelineState> r_st = bl.router_w_bf16 ? eng->p_router_bf16[T - 1u] : eng->p_router_f32[T - 1u];
                [enc setComputePipelineState:r_st];
                [enc setBuffer:sb offset:eng->scr.h_in atIndex:0];
                [enc setBuffer:bl.router_w.buf offset:bl.router_w.offset atIndex:1];
                [enc setBuffer:sb offset:eng->scr.r_logits atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            {
                [enc setComputePipelineState:eng->p_rht2048];
                [enc setBuffer:sb offset:eng->scr.h_in atIndex:0];
                [enc setBuffer:bl.gu_s_in.buf offset:bl.gu_s_in.offset atIndex:1];
                [enc setBuffer:sb offset:eng->scr.xr_gu atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            barrier();

            // Wave 2 (CONCURRENT): sh_swiglu + fused router_top8_plan_f456 (or fallback router_top8)!
            {
                Q4Dims cfg{T, 0u, 0u, 0u};
                [enc setComputePipelineState:eng->p_sh_swiglu];
                [enc setBuffer:sb offset:eng->scr.sh_gu atIndex:0];
                [enc setBuffer:sb offset:eng->scr.sh_mid atIndex:1];
                [enc setBytes:&cfg length:sizeof(cfg) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(T * 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            const bool both_f456 = (bl.gu_side.f456_mask != 0u && bl.dn_side.f456_mask != 0u);
            if (both_f456) {
                Q4Dims pcfg{T, bl.gu_side.f456_mask, bl.dn_side.f456_mask, 0u};
                [enc setComputePipelineState:eng->p_router_top8_plan_f456];
                [enc setBuffer:sb offset:eng->scr.r_logits atIndex:0];
                [enc setBuffer:bl.gu_side.exp_fid.buf offset:bl.gu_side.exp_fid.offset atIndex:1];
                [enc setBuffer:bl.dn_side.exp_fid.buf offset:bl.dn_side.exp_fid.offset atIndex:2];
                [enc setBuffer:sb offset:eng->scr.r_eids atIndex:3];
                [enc setBuffer:sb offset:eng->scr.r_topw atIndex:4];
                [enc setBuffer:sb offset:eng->scr.moe_f456_plan atIndex:5];
                [enc setBytes:&pcfg length:sizeof(pcfg) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();

                // Wave 3 (CONCURRENT): sh_dn overlaps behind Routed MoE GU!
                eng->encode_linear(enc, bl.sh_dn, T, sb, eng->scr.sh_mid, sb, eng->scr.sh_dn);
                eng->encode_moe_f456(enc, bl.gu_side, T, true, sb, eng->scr.xr_gu, eng->scr.gu_out);
                barrier();
            } else {
                {
                    [enc setComputePipelineState:eng->p_router_top8];
                    [enc setBuffer:sb offset:eng->scr.r_logits atIndex:0];
                    [enc setBuffer:sb offset:eng->scr.r_eids atIndex:1];
                    [enc setBuffer:sb offset:eng->scr.r_topw atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                barrier();

                // Wave 3: sh_dn overlaps CONCURRENTLY with MoE planner!
                eng->encode_linear(enc, bl.sh_dn, T, sb, eng->scr.sh_mid, sb, eng->scr.sh_dn);
                const bool any_f456 = (bl.gu_side.f456_mask != 0u || bl.dn_side.f456_mask != 0u);
                const bool need_legacy_plan = (T > 1u);
                if (any_f456) {
                    Q4Dims pcfg{T * 8u, bl.gu_side.f456_mask, bl.dn_side.f456_mask, 0u};
                    [enc setComputePipelineState:eng->p_moe_plan_f456];
                    [enc setBuffer:sb offset:eng->scr.r_eids atIndex:0];
                    [enc setBuffer:bl.gu_side.exp_fid.buf offset:bl.gu_side.exp_fid.offset atIndex:1];
                    [enc setBuffer:bl.dn_side.exp_fid.buf offset:bl.dn_side.exp_fid.offset atIndex:2];
                    [enc setBuffer:sb offset:eng->scr.moe_f456_plan atIndex:3];
                    [enc setBytes:&pcfg length:sizeof(pcfg) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                if (need_legacy_plan) {
                    const auto &leg_side = (bl.gu_side.pso_plan != nil) ? bl.gu_side : bl.dn_side;
                    uint32_t pmeta[1] = {T * 8u};
                    [enc setComputePipelineState:leg_side.pso_plan];
                    [enc setBuffer:sb offset:eng->scr.r_eids atIndex:0];
                    [enc setBuffer:leg_side.exp_fid.buf offset:leg_side.exp_fid.offset atIndex:1];
                    [enc setBytes:pmeta length:sizeof(pmeta) atIndex:2];
                    [enc setBuffer:sb offset:eng->scr.moe_plan atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                if (any_f456 || need_legacy_plan) barrier();

                // Routed MoE GU
                if (bl.gu_side.f456_mask != 0u) {
                    eng->encode_moe_f456(enc, bl.gu_side, T, true, sb, eng->scr.xr_gu, eng->scr.gu_out);
                } else {
                    eng->encode_moe_side(
                        enc, bl.gu_side, T, 8u, sb, eng->scr.xr_gu,
                        (T == 1u) ? eng->scr.r_eids : eng->scr.moe_plan, eng->scr.gu_out
                    );
                }
                barrier();
            }

            // SwiGLU + RHT-512
            {
                [enc setComputePipelineState:eng->p_swiglu_rht512];
                [enc setBuffer:sb offset:eng->scr.gu_out atIndex:0];
                [enc setBuffer:bl.dn_s_in_all.buf offset:bl.dn_s_in_all.offset atIndex:1];
                [enc setBuffer:sb offset:eng->scr.r_eids atIndex:2];
                [enc setBuffer:sb offset:eng->scr.xr_dn atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(T * 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
            }

            // Routed MoE DN
            if (bl.dn_side.f456_mask != 0u) {
                eng->encode_moe_f456(enc, bl.dn_side, T, false, sb, eng->scr.xr_dn, eng->scr.dn_out);
            } else {
                eng->encode_moe_side(
                    enc, bl.dn_side, T, 1u, sb, eng->scr.xr_dn,
                    (T == 1u) ? eng->scr.r_eids : eng->scr.moe_plan, eng->scr.dn_out
                );
            }
            barrier();

            // Fused MoE Reduce + Gated Shared Add -> m_out[T, 2048] (reads dn_out once!)
            {
                Q4Dims cfg{T, 0u, 0u, 0u};
                [enc setComputePipelineState:eng->p_moe_reduce];
                [enc setBuffer:sb offset:eng->scr.dn_out atIndex:0];
                [enc setBuffer:sb offset:eng->scr.r_topw atIndex:1];
                [enc setBuffer:sb offset:eng->scr.sh_dn atIndex:2];
                [enc setBuffer:sb offset:eng->scr.sh_gate atIndex:3];
                [enc setBuffer:sb offset:eng->scr.m_out atIndex:4];
                [enc setBytes:&cfg length:sizeof(cfg) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(T * 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
            }

            // --- Post-MLP HC Combine + Fused Next Layer (or Final Mixer) hc_norm ---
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
                Q4Dims cfg{T, do_nxt_norm ? 1u : 0u, 0u, 0u};
                [enc setComputePipelineState:eng->p_hc_combine_norm];
                [enc setBuffer:sb offset:h_cur_off atIndex:0];
                [enc setBuffer:sb offset:eng->scr.m_out atIndex:1];
                [enc setBuffer:sb offset:eng->scr.hc_inj atIndex:2];
                [enc setBuffer:nxt_norm.buf offset:nxt_norm.offset atIndex:3];
                [enc setBuffer:sb offset:h_nxt_off atIndex:4];
                [enc setBuffer:sb offset:eng->scr.h_norm atIndex:5];
                [enc setBytes:&cfg length:sizeof(cfg) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(T * 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
                std::swap(h_cur_off, h_nxt_off);
                h_norm_valid = do_nxt_norm;
            }
            if (li == 2u && eng->n_layers > 4u) {
                [enc endEncoding];
                [cb commit];
                cb = [eng->ctx->queue commandBuffer];
                enc = eng->use_serial
                    ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial]
                    : [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            }
        }

        // Optional wide_h_out copy [T, 8192] (for Native MTP!)
        if (b_wide.buf != nil) {
            Q4Dims cfg{T, 8192u, 8192u, 0u};
            [enc setComputePipelineState:eng->p_copy_strided];
            [enc setBuffer:sb offset:h_cur_off atIndex:0];
            [enc setBuffer:b_wide.buf offset:b_wide.offset atIndex:1];
            [enc setBytes:&cfg length:sizeof(cfg) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(32, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // --- Final Mixer + 248K LM Head ---
        if (need_final_norm) {
            eng->encode_hc(enc, eng->final_mixer, T, sb, eng->scr.h_norm, eng->scr.h_final, eng->scr.hc_inj);
            barrier();

            if (b_finh.buf != nil) {
                Q4Dims cfg{T, 2048u, 2048u, 0u};
                [enc setComputePipelineState:eng->p_copy_strided];
                [enc setBuffer:sb offset:eng->scr.h_final atIndex:0];
                [enc setBuffer:b_finh.buf offset:b_finh.offset atIndex:1];
                [enc setBytes:&cfg length:sizeof(cfg) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(8, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            if (b_aux.buf != nil && args->aux_capture_final != 0u) {
                Q4Dims cfg{T, 2048u, aux_total_slots * 2048u, aux_cur_slot * 2048u};
                [enc setComputePipelineState:eng->p_copy_strided];
                [enc setBuffer:sb offset:eng->scr.h_final atIndex:0];
                [enc setBuffer:b_aux.buf offset:b_aux.offset atIndex:1];
                [enc setBytes:&cfg length:sizeof(cfg) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(8, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            if (args->logits_mode != 0u && b_logits.buf != nil) {
                const uint32_t T_lm = (args->logits_mode == 1u) ? 1u : T;
                const NSUInteger hf_off = eng->scr.h_final + ((args->logits_mode == 1u) ? (NSUInteger)(T - 1u) * 2048u * 2u : 0u);
                const auto &bh = eng->lm_head;

                // Concurrent: Bucket 0 (276 dense rows) + Multi-Sign RHT-2048 for DenseStage!
                {
                    Q4Dims d{T_lm, bh.m0, 2048u, 0u};
                    id<MTLComputePipelineState> b0_st = bh.b0_is_bf16 ? eng->p_lm_bf16[T_lm - 1u] : eng->p_lm_fp16[T_lm - 1u];
                    [enc setComputePipelineState:b0_st];
                    [enc setBuffer:sb offset:hf_off atIndex:0];
                    [enc setBuffer:bh.b0_dense.buf offset:bh.b0_dense.offset atIndex:1];
                    [enc setBuffer:sb offset:eng->scr.lm_y0 atIndex:2];
                    [enc setBytes:&d length:sizeof(d) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((bh.m0 + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                {
                    Q4Dims d{T_lm, 0u, 0u, 0u};
                    [enc setComputePipelineState:eng->p_rht2048_multi];
                    [enc setBuffer:sb offset:hf_off atIndex:0];
                    [enc setBuffer:bh.s_in.buf offset:bh.s_in.offset atIndex:1];
                    [enc setBuffer:sb offset:eng->scr.lm_xr atIndex:2];
                    [enc setBytes:&d length:sizeof(d) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(bh.n_mats * T_lm, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                barrier();

                // DenseStage 248,044 rows (lm8/lm6/lm5 or lm8/rtr5/lm6) in 1 Metal 4 launch!
                {
                    const uint32_t sg = bh.stage_sg[T_lm - 1u];
                    const uint32_t ntg = bh.stage_ntg[T_lm - 1u];
                    uint32_t meta[3] = {bh.m1, bh.n_mats, ntg};
                    [enc setComputePipelineState:bh.stage_pso[T_lm - 1u]];
                    [enc setBuffer:sb offset:eng->scr.lm_xr atIndex:0];
                    [enc setBuffer:bh.codes.buf offset:bh.codes.offset atIndex:1];
                    [enc setBuffer:bh.scales.buf offset:bh.scales.offset atIndex:2];
                    [enc setBuffer:bh.levels.buf offset:bh.levels.offset atIndex:3];
                    [enc setBuffer:bh.dims.buf offset:bh.dims.offset atIndex:4];
                    for (int i = 0; i < 7; ++i) {
                        [enc setBuffer:bh.luts[i].buf offset:bh.luts[i].offset atIndex:(NSUInteger)(5 + i)];
                    }
                    [enc setBytes:meta length:sizeof(meta) atIndex:12];
                    [enc setBuffer:sb offset:eng->scr.lm_y1 atIndex:13];
                    [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(sg * 32u, 1, 1)];
                    barrier();
                }

                // Scatter [y0, y1] -> logits[T_lm, V] via inv_perm!
                {
                    Q4Dims cfg{T_lm, bh.vocab_size, bh.m0, bh.m1};
                    [enc setComputePipelineState:eng->p_lm_scatter];
                    [enc setBuffer:sb offset:eng->scr.lm_y0 atIndex:0];
                    [enc setBuffer:sb offset:eng->scr.lm_y1 atIndex:1];
                    [enc setBuffer:bh.inv_perm.buf offset:bh.inv_perm.offset atIndex:2];
                    [enc setBuffer:b_logits.buf offset:b_logits.offset atIndex:3];
                    [enc setBytes:&cfg length:sizeof(cfg) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((bh.vocab_size + 255u) / 256u, T_lm, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                if (args->compute_argmax != 0u) {
                    barrier();
                    Q4Dims cfg{T_lm, bh.vocab_size, 64u, 0u};
                    [enc setComputePipelineState:eng->p_argmax_part];
                    [enc setBuffer:b_logits.buf offset:b_logits.offset atIndex:0];
                    [enc setBuffer:iob offset:eng->io_amx_pids_off atIndex:1];
                    [enc setBuffer:iob offset:eng->io_amx_pvals_off atIndex:2];
                    [enc setBytes:&cfg length:sizeof(cfg) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(64, T_lm, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                    [enc setComputePipelineState:eng->p_argmax_reduce];
                    [enc setBuffer:iob offset:eng->io_amx_pids_off atIndex:0];
                    [enc setBuffer:iob offset:eng->io_amx_pvals_off atIndex:1];
                    [enc setBuffer:iob offset:eng->io_amx_ids_off atIndex:2];
                    [enc setBuffer:iob offset:eng->io_amx_vals_off atIndex:3];
                    [enc setBytes:&cfg length:sizeof(cfg) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(T_lm, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
            }
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        eng->ctx->last_gpu_ms = ([cb GPUEndTime] - [cb_first GPUStartTime]) * 1000.0;
        if ([cb status] == MTLCommandBufferStatusCompleted && args->compute_argmax != 0u && args->logits_mode != 0u) {
            const uint32_t T_lm = (args->logits_mode == 1u) ? 1u : T;
            const uint32_t *amx = (const uint32_t *)(io_base + eng->io_amx_ids_off);
            for (uint32_t t = 0u; t < T_lm; ++t) args->argmax_out[t] = amx[t];
        }
        return ([cb status] == MTLCommandBufferStatusCompleted) ? 0 : -20;
    }
}

static int q4_encode_rollback(
    Q4NativeEngine *eng,
    id<MTLComputeCommandEncoder> enc,
    const Q4CacheDesc *cache,
    uint32_t n_keep,
    uint32_t start_pos
) {
    if (!eng->rb_buf || !cache) return -1;
    for (uint32_t li = 0; li < eng->n_layers; ++li) {
        const auto &bl = eng->layers[li];
        if (bl.has_ple) {
            auto c_pc = eng->ctx->wrap(cache->ple_conv[li], true);
            if (!c_pc.buf) return -2;
            Q4Dims cfg{n_keep, 0u, 0u, 0u};
            [enc setComputePipelineState:eng->p_ple_rb];
            [enc setBuffer:eng->rb_buf offset:(eng->rb.ple_prev_conv + (size_t)bl.ple_slot * eng->rb.ple_conv_stride) atIndex:0];
            [enc setBuffer:eng->rb_buf offset:(eng->rb.ple_gvn_hist + (size_t)bl.ple_slot * eng->rb.ple_gvn_stride) atIndex:1];
            [enc setBuffer:c_pc.buf offset:c_pc.offset atIndex:2];
            [enc setBytes:&cfg length:sizeof(cfg) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (!bl.is_full_attn) {
            auto c_gc = eng->ctx->wrap(cache->gdn_conv[li], true);
            auto c_gr = eng->ctx->wrap(cache->gdn_rec[li], true);
            auto c_ga = eng->ctx->wrap(cache->gdn_rec_alt[li], true);
            if (!c_gc.buf || !c_gr.buf || !c_ga.buf) return -3;
            {
                Q4Dims cfg{n_keep, 0u, 0u, 0u};
                [enc setComputePipelineState:eng->p_gdn_conv_rb];
                [enc setBuffer:eng->rb_buf offset:(eng->rb.gdn_prev_conv + (size_t)bl.gdn_slot * eng->rb.gdn_conv_stride) atIndex:0];
                [enc setBuffer:eng->rb_buf offset:(eng->rb.gdn_qkv_hist + (size_t)bl.gdn_slot * eng->rb.gdn_qkv_stride) atIndex:1];
                [enc setBuffer:c_gc.buf offset:c_gc.offset atIndex:2];
                [enc setBytes:&cfg length:sizeof(cfg) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            {
                Q4Dims cfg{n_keep, 1u, 0u, 0u}; // state_only = 1
                [enc setComputePipelineState:eng->p_gdn_step];
                [enc setBuffer:eng->rb_buf offset:(eng->rb.gdn_x_hist + (size_t)bl.gdn_slot * eng->rb.gdn_x_stride) atIndex:0];
                [enc setBuffer:eng->rb_buf offset:(eng->rb.gdn_ab_hist + (size_t)bl.gdn_slot * eng->rb.gdn_ab_stride) atIndex:1];
                [enc setBuffer:bl.gdn_A_exp_neg.buf offset:bl.gdn_A_exp_neg.offset atIndex:2];
                [enc setBuffer:bl.gdn_dt_bias.buf offset:bl.gdn_dt_bias.offset atIndex:3];
                [enc setBuffer:c_gr.buf offset:c_gr.offset atIndex:4];
                [enc setBuffer:c_gr.buf offset:c_gr.offset atIndex:5];
                [enc setBuffer:c_ga.buf offset:c_ga.offset atIndex:6];
                [enc setBytes:&cfg length:sizeof(cfg) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(1, 16, 32) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            }
        } else {
            auto c_qr = eng->ctx->wrap(cache->qsa_k_raw[li], true);
            if (!c_qr.buf) return -4;
            Q4Dims cfg{n_keep, start_pos, cache->raw_ring, 0u};
            [enc setComputePipelineState:eng->p_qsa_raw_rb];
            [enc setBuffer:eng->rb_buf offset:(eng->rb.qsa_prev_ring + (size_t)bl.qsa_slot * eng->rb.qsa_ring_stride) atIndex:0];
            [enc setBuffer:eng->rb_buf offset:(eng->rb.qsa_ik_hist + (size_t)bl.qsa_slot * eng->rb.qsa_ik_stride) atIndex:1];
            [enc setBuffer:c_qr.buf offset:c_qr.offset atIndex:2];
            [enc setBytes:&cfg length:sizeof(cfg) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }
    return 0;
}

int q4_engine_rollback(Q4NativeEngine *eng, const Q4CacheDesc *cache, uint32_t n_keep, uint32_t start_pos) {
    if (!eng || !eng->model_bound || !cache || !eng->rb_buf || n_keep == 0u || n_keep > 8u) return -1;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [eng->ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        int rc = q4_encode_rollback(eng, enc, cache, n_keep, start_pos);
        if (rc != 0) { [enc endEncoding]; return rc; }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        eng->ctx->last_gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
        return ([cb status] == MTLCommandBufferStatusCompleted) ? 0 : -10;
    }
}

static int q4_encode_commit_tree(
    Q4NativeEngine *eng,
    id<MTLComputeCommandEncoder> enc,
    const Q4CacheDesc *cache,
    const uint32_t *path_nodes,
    uint32_t n_keep,
    uint32_t start_pos,
    uint32_t is_linear_prefix
) {
    if (!eng->rb_buf || !cache || !path_nodes || n_keep == 0u || n_keep > 8u) return -1;
    auto b_cos = eng->ctx->wrap(cache->cos_table, true);
    auto b_sin = eng->ctx->wrap(cache->sin_table, true);
    if (!b_cos.buf || !b_sin.buf) return -2;
    id<MTLBuffer> sb = eng->ctx->ensure_scratch(eng->scr.total_bytes);

    uint32_t path_meta[9] = {n_keep, 0, 0, 0, 0, 0, 0, 0, 0};
    for (uint32_t s = 0u; s < n_keep; ++s) path_meta[1u + s] = path_nodes[s];

    for (uint32_t li = 0; li < eng->n_layers; ++li) {
        const auto &bl = eng->layers[li];
        if (bl.has_ple) {
            auto c_pc = eng->ctx->wrap(cache->ple_conv[li], true);
            if (!c_pc.buf) return -3;
            [enc setComputePipelineState:eng->p_ple_commit_path];
            [enc setBuffer:eng->rb_buf offset:(eng->rb.ple_prev_conv + (size_t)bl.ple_slot * eng->rb.ple_conv_stride) atIndex:0];
            [enc setBuffer:eng->rb_buf offset:(eng->rb.ple_gvn_hist + (size_t)bl.ple_slot * eng->rb.ple_gvn_stride) atIndex:1];
            [enc setBuffer:c_pc.buf offset:c_pc.offset atIndex:2];
            [enc setBytes:path_meta length:sizeof(path_meta) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (!bl.is_full_attn) {
            auto c_gc = eng->ctx->wrap(cache->gdn_conv[li], true);
            auto c_gr = eng->ctx->wrap(cache->gdn_rec[li], true);
            if (!c_gc.buf || !c_gr.buf) return -4;
            {
                [enc setComputePipelineState:eng->p_gdn_conv_commit_path];
                [enc setBuffer:eng->rb_buf offset:(eng->rb.gdn_prev_conv + (size_t)bl.gdn_slot * eng->rb.gdn_conv_stride) atIndex:0];
                [enc setBuffer:eng->rb_buf offset:(eng->rb.gdn_qkv_hist + (size_t)bl.gdn_slot * eng->rb.gdn_qkv_stride) atIndex:1];
                [enc setBuffer:c_gc.buf offset:c_gc.offset atIndex:2];
                [enc setBytes:path_meta length:sizeof(path_meta) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            {
                [enc setComputePipelineState:eng->p_gdn_step_path];
                [enc setBuffer:eng->rb_buf offset:(eng->rb.gdn_x_hist + (size_t)bl.gdn_slot * eng->rb.gdn_x_stride) atIndex:0];
                [enc setBuffer:eng->rb_buf offset:(eng->rb.gdn_ab_hist + (size_t)bl.gdn_slot * eng->rb.gdn_ab_stride) atIndex:1];
                [enc setBuffer:bl.gdn_A_exp_neg.buf offset:bl.gdn_A_exp_neg.offset atIndex:2];
                [enc setBuffer:bl.gdn_dt_bias.buf offset:bl.gdn_dt_bias.offset atIndex:3];
                [enc setBuffer:c_gr.buf offset:c_gr.offset atIndex:4];
                [enc setBytes:path_meta length:sizeof(path_meta) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(1, 16, 32) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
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
                uint32_t cmeta[12] = {n_keep, start_pos, cache->cap, cache->kv_bits, 0, 0, 0, 0, 0, 0, 0, 0};
                for (uint32_t s = 0u; s < n_keep; ++s) cmeta[4u + s] = path_nodes[s];
                [enc setComputePipelineState:eng->p_qsa_compact_kv_path];
                [enc setBuffer:c_kc.buf offset:c_kc.offset atIndex:0];
                [enc setBuffer:c_ks.buf offset:c_ks.offset atIndex:1];
                [enc setBuffer:c_kb.buf offset:c_kb.offset atIndex:2];
                [enc setBuffer:c_vc.buf offset:c_vc.offset atIndex:3];
                [enc setBuffer:c_vs.buf offset:c_vs.offset atIndex:4];
                [enc setBuffer:c_vb.buf offset:c_vb.offset atIndex:5];
                [enc setBytes:cmeta length:sizeof(cmeta) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            {
                uint32_t ikm[11] = {n_keep, start_pos, cache->raw_ring, 0, 0, 0, 0, 0, 0, 0, 0};
                for (uint32_t s = 0u; s < n_keep; ++s) ikm[3u + s] = path_nodes[s];
                [enc setComputePipelineState:eng->p_qsa_commit_ik_path];
                [enc setBuffer:eng->rb_buf offset:(eng->rb.qsa_ik_hist + (size_t)bl.qsa_slot * eng->rb.qsa_ik_stride) atIndex:0];
                [enc setBuffer:bl.qsa_idx_k_norm.buf offset:bl.qsa_idx_k_norm.offset atIndex:1];
                [enc setBuffer:b_cos.buf offset:b_cos.offset atIndex:2];
                [enc setBuffer:b_sin.buf offset:b_sin.offset atIndex:3];
                [enc setBuffer:c_qr.buf offset:c_qr.offset atIndex:4];
                [enc setBuffer:c_qc.buf offset:c_qc.offset atIndex:5];
                [enc setBytes:ikm length:sizeof(ikm) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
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
    if (!eng || !eng->model_bound || !cache || !eng->rb_buf || !path_nodes || n_keep == 0u || n_keep > 8u) return -1;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [eng->ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        int rc = q4_encode_commit_tree(eng, enc, cache, path_nodes, n_keep, start_pos, is_linear_prefix);
        if (rc != 0) { [enc endEncoding]; return rc; }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        eng->ctx->last_gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
        return ([cb status] == MTLCommandBufferStatusCompleted) ? 0 : -10;
    }
}

double q4_engine_last_gpu_ms(const Q4NativeEngine *eng) {
    return (eng && eng->ctx) ? eng->ctx->last_gpu_ms : 0.0;
}

uint64_t q4_engine_scratch_bytes(const Q4NativeEngine *eng) {
    return (eng && eng->ctx) ? (uint64_t)(eng->ctx->scratch_cap + eng->rb_cap + eng->io_cap) : 0ULL;
}

int q4_engine_test_topk(
    Q4NativeEngine *eng,
    uint32_t T,
    uint32_t n_groups,
    uint32_t keep,
    LamqPtrView scores_f32,
    LamqPtrView out_ids_u32
) {
    if (!eng || !eng->ctx || !eng->p_qsa_topk || T == 0u || keep == 0u) return -1;
    @autoreleasepool {
        auto bs = eng->ctx->wrap_fresh(scores_f32);
        auto bo = eng->ctx->wrap_fresh(out_ids_u32);
        if (!bs.buf || !bo.buf) return -2;
        Q4Dims cfg{T, n_groups, keep, 0u};
        id<MTLCommandBuffer> cb = [eng->ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:eng->p_qsa_topk];
        [enc setBuffer:bs.buf offset:bs.offset atIndex:0];
        [enc setBuffer:bo.buf offset:bo.offset atIndex:1];
        [enc setBytes:&cfg length:sizeof(cfg) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return ([cb status] == MTLCommandBufferStatusCompleted) ? 0 : -3;
    }
}

int q4_engine_bind_mtp(Q4NativeEngine *eng, const Q4MTPDesc *desc) {
    if (!eng || !eng->ctx || !eng->model_bound || !desc) return -1;
    @autoreleasepool {
        eng->mtp = Q4BoundMTP{};
        auto &bm = eng->mtp;
        bm.norm_emb = eng->ctx->wrap_fresh(desc->norm_emb);
        bm.norm_hid = eng->ctx->wrap_fresh(desc->norm_hid);
        bm.fc_emb = eng->bind_linear(desc->fc_emb, true);
        bm.fc_hid = eng->bind_linear(desc->fc_hid, true);
        bm.final_mixer = eng->bind_hc(desc->final_mixer, true);

        const auto &ld = desc->layer;
        auto &bl = bm.layer;
        bl.layer_idx = 0;
        bl.is_full_attn = 1;
        bl.has_ple = 0;
        bl.attn_hc = eng->bind_hc(ld.attn_hc, true);
        bl.mlp_hc = eng->bind_hc(ld.mlp_hc, true);
        bl.qsa_q_proj = eng->bind_linear(ld.qsa_q_proj, true);
        bl.qsa_o_proj = eng->bind_linear(ld.qsa_o_proj, true);
        bl.qsa_kv_idx_w = eng->ctx->wrap_fresh(ld.qsa_kv_idx_w);
        bl.qsa_q_norm = eng->ctx->wrap_fresh(ld.qsa_q_norm);
        bl.qsa_k_norm = eng->ctx->wrap_fresh(ld.qsa_k_norm);
        bl.qsa_idx_q_norm = eng->ctx->wrap_fresh(ld.qsa_idx_q_norm);
        bl.qsa_idx_k_norm = eng->ctx->wrap_fresh(ld.qsa_idx_k_norm);
        bl.sh_gu = eng->bind_linear(ld.sh_gu, true);
        bl.sh_dn = eng->bind_linear(ld.sh_dn, true);
        bl.sh_gate_w = eng->ctx->wrap_fresh(ld.sh_gate_w);
        bl.router_w = eng->ctx->wrap_fresh(ld.router_w);
        bl.router_w_bf16 = ld.router_w_bf16;
        bl.gu_s_in = eng->ctx->wrap_fresh(ld.gu_s_in);
        bl.dn_s_in_all = eng->ctx->wrap_fresh(ld.dn_s_in_all);
        if (!eng->bind_moe_side(ld.gu_side, bl.gu_side, true)) return -2;
        if (!eng->bind_moe_side(ld.dn_side, bl.dn_side, true)) return -3;

        bm.draft_stage_mats = desc->draft_stage_mats;
        bm.draft_stage_rows = desc->draft_stage_rows;
        if (bm.draft_stage_mats > 0u) {
            for (int i = 0; i < 8; ++i) {
                bm.draft_stage_sg[i] = desc->draft_stage_sg[i];
                bm.draft_stage_ntg[i] = desc->draft_stage_ntg[i];
                bm.draft_stage_pso[i] = desc->draft_stage_kname[i] ? eng->ctx->pso(desc->draft_stage_kname[i]) : nil;
                if (!bm.draft_stage_pso[i]) return -4;
            }
        }
        if (!bm.norm_emb.buf || !bm.norm_hid.buf || !bl.qsa_kv_idx_w.buf) return -5;
        bm.bound = true;
        return 0;
    }
}

void *q4_engine_mtp_mixed_ptr(Q4NativeEngine *eng) { return q4_engine_io_final_ptr(eng); }
void *q4_engine_mtp_h_ptr(Q4NativeEngine *eng) { return q4_engine_io_wide_ptr(eng); }
void *q4_engine_mtp_logits_ptr(Q4NativeEngine *eng) { return q4_engine_io_logits_ptr(eng); }

static void q4_encode_mtp_prefix_and_kv(
    Q4NativeEngine *eng,
    id<MTLComputeCommandEncoder> enc,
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
    bool use_gpu_tok,
    const int32_t *token_ids
) {
    const auto &bm = eng->mtp;
    const auto &bl = bm.layer;
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

    // 1. Pre-FC RMSNorm on tok_emb[T,2048] (or direct GPU embed_dense lookup!) + h_wide[T,4,2048] -> en, hn
    {
        Q4Dims cfg{T, use_gpu_tok ? 1u : 0u, (uint32_t)eng->has_gpu_rows, 0u};
        [enc setComputePipelineState:eng->p_mtp_pre_norm];
        [enc setBuffer:b_tok.buf offset:b_tok.offset atIndex:0];
        [enc setBuffer:b_hw.buf offset:b_hw.offset atIndex:1];
        [enc setBuffer:bm.norm_emb.buf offset:bm.norm_emb.offset atIndex:2];
        [enc setBuffer:bm.norm_hid.buf offset:bm.norm_hid.offset atIndex:3];
        [enc setBuffer:sb offset:eng->scr.mtp_en atIndex:4];
        [enc setBuffer:sb offset:eng->scr.mtp_hn atIndex:5];
        [enc setBuffer:(eng->embed_dense.buf ? eng->embed_dense.buf : sb)
                offset:(eng->embed_dense.buf ? eng->embed_dense.offset : 0) atIndex:6];
        [enc setBuffer:(eng->embed_rows.buf ? eng->embed_rows.buf : sb)
                offset:(eng->embed_rows.buf ? eng->embed_rows.offset : 0) atIndex:7];
        [enc setBytes:token_ids length:(8u * sizeof(int32_t)) atIndex:8];
        [enc setBytes:&cfg length:sizeof(cfg) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(T * 5u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();
    }

    // 2. Concurrent fc_emb(T) + batched fc_hid(4*T when <=8 -> reads fc_hid weight ONCE instead of 4x!)
    eng->encode_linear(enc, bm.fc_emb, T, sb, eng->scr.mtp_en, sb, eng->scr.mtp_pe);
    if (T <= 2u) {
        eng->encode_linear(enc, bm.fc_hid, T * 4u, sb, eng->scr.mtp_hn, sb, eng->scr.mtp_ph);
    } else {
        for (uint32_t c = 0u; c < 4u; ++c) {
            const NSUInteger off_c = (NSUInteger)c * T * 2048u * 2u;
            eng->encode_linear(enc, bm.fc_hid, T, sb, eng->scr.mtp_hn + off_c, sb, eng->scr.mtp_ph + off_c);
        }
    }
    barrier();

    // 3. Fused pe + ph -> h_a[T,8192] + attn_hc.hc_norm -> h_norm[T,8192]
    {
        Q4Dims cfg{T, 0u, 0u, 0u};
        [enc setComputePipelineState:eng->p_mtp_fc_add_norm];
        [enc setBuffer:sb offset:eng->scr.mtp_pe atIndex:0];
        [enc setBuffer:sb offset:eng->scr.mtp_ph atIndex:1];
        [enc setBuffer:bl.attn_hc.hc_norm.buf offset:bl.attn_hc.hc_norm.offset atIndex:2];
        [enc setBuffer:sb offset:eng->scr.h_a atIndex:3];
        [enc setBuffer:sb offset:eng->scr.h_norm atIndex:4];
        [enc setBytes:&cfg length:sizeof(cfg) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(T * 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();
    }

    // 4. Attention HC Mixer -> h_in[T, 2048], hc_inj[T, 4]
    eng->encode_hc(enc, bl.attn_hc, T, sb, eng->scr.h_norm, eng->scr.h_in, eng->scr.hc_inj);
    barrier();

    // 5. QSA Projections (concurrent q_proj + kv_idx_w; skip q_proj when cache_only!)
    if (!cache_only) {
        eng->encode_linear(enc, bl.qsa_q_proj, T, sb, eng->scr.h_in, sb, eng->scr.q_raw);
    }
    {
        Q4Dims d{T, 1664u, 2048u, 0u};
        [enc setComputePipelineState:eng->p_bf16[T - 1u]];
        [enc setBuffer:sb offset:eng->scr.h_in atIndex:0];
        [enc setBuffer:bl.qsa_kv_idx_w.buf offset:bl.qsa_kv_idx_w.offset atIndex:1];
        [enc setBuffer:sb offset:eng->scr.kv_idx atIndex:2];
        [enc setBytes:&d length:sizeof(d) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((1664u + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    barrier();

    // 6. Concurrent Q/KV/IQ/IK prep & cache writes (rope_start = start_pos + 1 + rope_delta!)
    if (!cache_only) {
        Q4Dims cfg{T, rope_start, 0u, 0u};
        [enc setComputePipelineState:eng->p_qsa_prep_q];
        [enc setBuffer:sb offset:eng->scr.q_raw atIndex:0];
        [enc setBuffer:bl.qsa_q_norm.buf offset:bl.qsa_q_norm.offset atIndex:1];
        [enc setBuffer:b_cos.buf offset:b_cos.offset atIndex:2];
        [enc setBuffer:b_sin.buf offset:b_sin.offset atIndex:3];
        [enc setBuffer:sb offset:eng->scr.q_rot atIndex:4];
        [enc setBuffer:sb offset:eng->scr.gate atIndex:5];
        [enc setBytes:&cfg length:sizeof(cfg) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(T * 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    {
        uint32_t kv_meta[5] = {T, start_pos, rope_start, cache->cap, 0u};
        [enc setComputePipelineState:eng->p_qsa_kv_store[kv_idx_mode]];
        [enc setBuffer:sb offset:eng->scr.kv_idx atIndex:0];
        [enc setBuffer:bl.qsa_k_norm.buf offset:bl.qsa_k_norm.offset atIndex:1];
        [enc setBuffer:b_cos.buf offset:b_cos.offset atIndex:2];
        [enc setBuffer:b_sin.buf offset:b_sin.offset atIndex:3];
        [enc setBuffer:c_kc.buf offset:c_kc.offset atIndex:4];
        [enc setBuffer:c_ks.buf offset:c_ks.offset atIndex:5];
        [enc setBuffer:c_kb.buf offset:c_kb.offset atIndex:6];
        [enc setBuffer:c_vc.buf offset:c_vc.offset atIndex:7];
        [enc setBuffer:c_vs.buf offset:c_vs.offset atIndex:8];
        [enc setBuffer:c_vb.buf offset:c_vb.offset atIndex:9];
        [enc setBytes:kv_meta length:sizeof(kv_meta) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(T * 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    if (!cache_only) {
        Q4Dims cfg{T, rope_start, 0u, 0u};
        [enc setComputePipelineState:eng->p_qsa_prep_iq];
        [enc setBuffer:sb offset:eng->scr.kv_idx atIndex:0];
        [enc setBuffer:bl.qsa_idx_q_norm.buf offset:bl.qsa_idx_q_norm.offset atIndex:1];
        [enc setBuffer:b_cos.buf offset:b_cos.offset atIndex:2];
        [enc setBuffer:b_sin.buf offset:b_sin.offset atIndex:3];
        [enc setBuffer:sb offset:eng->scr.iq_rot atIndex:4];
        [enc setBytes:&cfg length:sizeof(cfg) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(T * 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    {
        uint32_t meta[6] = {T, start_pos, cache->raw_ring, 0u, rope_off, cache->raw_width ? cache->raw_width : 256u};
        [enc setComputePipelineState:eng->p_qsa_update_ik];
        [enc setBuffer:sb offset:eng->scr.kv_idx atIndex:0];
        [enc setBuffer:bl.qsa_idx_k_norm.buf offset:bl.qsa_idx_k_norm.offset atIndex:1];
        [enc setBuffer:b_cos.buf offset:b_cos.offset atIndex:2];
        [enc setBuffer:b_sin.buf offset:b_sin.offset atIndex:3];
        [enc setBuffer:c_qr.buf offset:c_qr.offset atIndex:4];
        [enc setBuffer:c_qc.buf offset:c_qc.offset atIndex:5];
        [enc setBuffer:sb offset:0 atIndex:6];
        [enc setBuffer:sb offset:0 atIndex:7];
        [enc setBytes:meta length:sizeof(meta) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

int q4_engine_mtp_forward(Q4NativeEngine *eng, const Q4MTPCacheDesc *cache, Q4MTPArgs *args) {
    if (!eng || !eng->mtp.bound || !cache || !args) return -1;
    const uint32_t T = args->T;
    if (T == 0u || T > 8u) return -2;
    const int kv_idx_mode = (cache->kv_bits == 0u) ? 0 : (cache->kv_bits == 8u ? 1 : (cache->kv_bits == 4u ? 2 : -1));
    if (kv_idx_mode < 0) return -3;

    @autoreleasepool {
        const auto &bm = eng->mtp;
        const auto &bl = bm.layer;
        const uint32_t start_pos = args->start_pos;
        const uint32_t end_pos = start_pos + T;
        const uint32_t rope_off = (uint32_t)(1 + args->rope_delta);
        const uint32_t rope_start = start_pos + rope_off;
        const uint32_t n_groups = end_pos / eng->indexer_gs;
        if (n_groups > eng->scr.max_groups_cap) {
            const uint32_t new_g = std::max<uint32_t>(n_groups, eng->scr.max_groups_cap * 2u);
            eng->scr.build(new_g, eng->lm_head.m0, eng->lm_head.m1, eng->lm_head.n_mats);
        }
        id<MTLBuffer> sb = eng->ctx->ensure_scratch(eng->scr.total_bytes);
        if (!sb) return -4;
        id<MTLBuffer> iob = eng->io_buf;
        uint8_t *io_base = (uint8_t *)[iob contents];

        auto b_cos = eng->ctx->wrap(cache->cos_table, true);
        auto b_sin = eng->ctx->wrap(cache->sin_table, true);

        const bool use_gpu_tok = (args->use_gpu_tok != 0u && eng->has_gpu_embed != 0);
        LamqBufRef b_tok{iob, (NSUInteger)eng->io_ple_off, (NSUInteger)(T * 2048u * 2u)};
        if (!use_gpu_tok) {
            const void *src = args->tok_emb_cpu ? args->tok_emb_cpu : (const void *)(uintptr_t)args->tok_emb.ptr;
            if (!src) return -5;
            std::memcpy(io_base + eng->io_ple_off, src, (size_t)T * 2048u * 2u);
        }
        LamqBufRef b_hw{iob, (NSUInteger)eng->io_aux_off, (NSUInteger)(T * 8192u * 2u)};
        if (args->use_io_h_wide != 0u) {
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

        id<MTLCommandBuffer> cb = [eng->ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

        q4_encode_mtp_prefix_and_kv(
            eng, enc, sb, b_tok, b_hw, b_cos, b_sin,
            c_kc, c_ks, c_kb, c_vc, c_vs, c_vb, c_qr, c_qc,
            cache, kv_idx_mode, T, start_pos, rope_off, rope_start,
            args->cache_only != 0u, use_gpu_tok, args->token_ids
        );
        NSUInteger h_cur_off = eng->scr.h_a;
        NSUInteger h_nxt_off = eng->scr.h_b;

        if (!args->cache_only) {
            barrier();
            const bool is_sparse = (end_pos > eng->indexer_budget);
            const uint32_t keep = std::min<uint32_t>(eng->indexer_budget / eng->indexer_gs, n_groups);
            if (is_sparse) {
                {
                    Q4Dims cfg{T, start_pos, n_groups, 0u};
                    [enc setComputePipelineState:eng->p_qsa_score];
                    [enc setBuffer:sb offset:eng->scr.iq_rot atIndex:0];
                    [enc setBuffer:c_qc.buf offset:c_qc.offset atIndex:1];
                    [enc setBuffer:sb offset:eng->scr.qsa_scores atIndex:2];
                    [enc setBytes:&cfg length:sizeof(cfg) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((n_groups + 31u) / 32u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                }
                {
                    Q4Dims cfg{T, n_groups, keep, 0u};
                    [enc setComputePipelineState:eng->p_qsa_topk];
                    [enc setBuffer:sb offset:eng->scr.qsa_scores atIndex:0];
                    [enc setBuffer:sb offset:eng->scr.group_ids atIndex:1];
                    [enc setBytes:&cfg length:sizeof(cfg) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                }
            }
            {
                constexpr uint32_t N_SPLITS = 8u;
                uint32_t meta[8] = {T, start_pos, cache->cap, N_SPLITS, keep, 0u, 0u, 0u};
                id<MTLComputePipelineState> sdpa_st = is_sparse
                    ? eng->p_qsa_sparse_sdpa[kv_idx_mode]
                    : eng->p_qsa_dense_sdpa[kv_idx_mode];
                [enc setComputePipelineState:sdpa_st];
                [enc setBuffer:sb offset:eng->scr.q_rot atIndex:0];
                [enc setBuffer:c_kc.buf offset:c_kc.offset atIndex:1];
                [enc setBuffer:c_ks.buf offset:c_ks.offset atIndex:2];
                [enc setBuffer:c_kb.buf offset:c_kb.offset atIndex:3];
                [enc setBuffer:c_vc.buf offset:c_vc.offset atIndex:4];
                [enc setBuffer:c_vs.buf offset:c_vs.offset atIndex:5];
                [enc setBuffer:c_vb.buf offset:c_vb.offset atIndex:6];
                [enc setBuffer:sb offset:eng->scr.group_ids atIndex:7];
                [enc setBuffer:sb offset:eng->scr.o_part atIndex:8];
                [enc setBuffer:sb offset:eng->scr.lse_part atIndex:9];
                [enc setBytes:meta length:sizeof(meta) atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake(1, T * 2u, N_SPLITS) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
            }
            {
                Q4Dims cfg{T, 8u, 0u, 0u};
                [enc setComputePipelineState:eng->p_qsa_merge_gate];
                [enc setBuffer:sb offset:eng->scr.o_part atIndex:0];
                [enc setBuffer:sb offset:eng->scr.lse_part atIndex:1];
                [enc setBuffer:sb offset:eng->scr.gate atIndex:2];
                [enc setBuffer:sb offset:eng->scr.attn_gated atIndex:3];
                [enc setBytes:&cfg length:sizeof(cfg) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(T * 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
            }
            eng->encode_linear(enc, bl.qsa_o_proj, T, sb, eng->scr.attn_gated, sb, eng->scr.a_out);
            barrier();

            // 7. Post-Attention HC Combine + MLP hc_norm
            {
                Q4Dims cfg{T, 1u, 0u, 0u};
                [enc setComputePipelineState:eng->p_hc_combine_norm];
                [enc setBuffer:sb offset:h_cur_off atIndex:0];
                [enc setBuffer:sb offset:eng->scr.a_out atIndex:1];
                [enc setBuffer:sb offset:eng->scr.hc_inj atIndex:2];
                [enc setBuffer:bl.mlp_hc.hc_norm.buf offset:bl.mlp_hc.hc_norm.offset atIndex:3];
                [enc setBuffer:sb offset:h_nxt_off atIndex:4];
                [enc setBuffer:sb offset:eng->scr.h_norm atIndex:5];
                [enc setBytes:&cfg length:sizeof(cfg) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(T * 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
                std::swap(h_cur_off, h_nxt_off);
            }

            // 8. MLP HC Mixer + 256-Expert MoE + Shared Expert
            eng->encode_hc(enc, bl.mlp_hc, T, sb, eng->scr.h_norm, eng->scr.h_in, eng->scr.hc_inj);
            barrier();

            eng->encode_linear(enc, bl.sh_gu, T, sb, eng->scr.h_in, sb, eng->scr.sh_gu);
            {
                Q4Dims d{T, 1u, 2048u, 0u};
                [enc setComputePipelineState:eng->p_bf16[T - 1u]];
                [enc setBuffer:sb offset:eng->scr.h_in atIndex:0];
                [enc setBuffer:bl.sh_gate_w.buf offset:bl.sh_gate_w.offset atIndex:1];
                [enc setBuffer:sb offset:eng->scr.sh_gate atIndex:2];
                [enc setBytes:&d length:sizeof(d) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            {
                id<MTLComputePipelineState> r_st = bl.router_w_bf16 ? eng->p_router_bf16[T - 1u] : eng->p_router_f32[T - 1u];
                [enc setComputePipelineState:r_st];
                [enc setBuffer:sb offset:eng->scr.h_in atIndex:0];
                [enc setBuffer:bl.router_w.buf offset:bl.router_w.offset atIndex:1];
                [enc setBuffer:sb offset:eng->scr.r_logits atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            {
                [enc setComputePipelineState:eng->p_rht2048];
                [enc setBuffer:sb offset:eng->scr.h_in atIndex:0];
                [enc setBuffer:bl.gu_s_in.buf offset:bl.gu_s_in.offset atIndex:1];
                [enc setBuffer:sb offset:eng->scr.xr_gu atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            barrier();

            {
                Q4Dims cfg{T, 0u, 0u, 0u};
                [enc setComputePipelineState:eng->p_sh_swiglu];
                [enc setBuffer:sb offset:eng->scr.sh_gu atIndex:0];
                [enc setBuffer:sb offset:eng->scr.sh_mid atIndex:1];
                [enc setBytes:&cfg length:sizeof(cfg) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(T * 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            const bool both_f456 = (bl.gu_side.f456_mask != 0u && bl.dn_side.f456_mask != 0u);
            if (both_f456) {
                Q4Dims pcfg{T, bl.gu_side.f456_mask, bl.dn_side.f456_mask, 0u};
                [enc setComputePipelineState:eng->p_router_top8_plan_f456];
                [enc setBuffer:sb offset:eng->scr.r_logits atIndex:0];
                [enc setBuffer:bl.gu_side.exp_fid.buf offset:bl.gu_side.exp_fid.offset atIndex:1];
                [enc setBuffer:bl.dn_side.exp_fid.buf offset:bl.dn_side.exp_fid.offset atIndex:2];
                [enc setBuffer:sb offset:eng->scr.r_eids atIndex:3];
                [enc setBuffer:sb offset:eng->scr.r_topw atIndex:4];
                [enc setBuffer:sb offset:eng->scr.moe_f456_plan atIndex:5];
                [enc setBytes:&pcfg length:sizeof(pcfg) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();

                eng->encode_linear(enc, bl.sh_dn, T, sb, eng->scr.sh_mid, sb, eng->scr.sh_dn);
                eng->encode_moe_f456(enc, bl.gu_side, T, true, sb, eng->scr.xr_gu, eng->scr.gu_out);
                barrier();
            } else {
                {
                    [enc setComputePipelineState:eng->p_router_top8];
                    [enc setBuffer:sb offset:eng->scr.r_logits atIndex:0];
                    [enc setBuffer:sb offset:eng->scr.r_eids atIndex:1];
                    [enc setBuffer:sb offset:eng->scr.r_topw atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                barrier();

                eng->encode_linear(enc, bl.sh_dn, T, sb, eng->scr.sh_mid, sb, eng->scr.sh_dn);
                const bool any_f456 = (bl.gu_side.f456_mask != 0u || bl.dn_side.f456_mask != 0u);
                const bool need_legacy_plan = (T > 1u);
                if (any_f456) {
                    Q4Dims pcfg{T * 8u, bl.gu_side.f456_mask, bl.dn_side.f456_mask, 0u};
                    [enc setComputePipelineState:eng->p_moe_plan_f456];
                    [enc setBuffer:sb offset:eng->scr.r_eids atIndex:0];
                    [enc setBuffer:bl.gu_side.exp_fid.buf offset:bl.gu_side.exp_fid.offset atIndex:1];
                    [enc setBuffer:bl.dn_side.exp_fid.buf offset:bl.dn_side.exp_fid.offset atIndex:2];
                    [enc setBuffer:sb offset:eng->scr.moe_f456_plan atIndex:3];
                    [enc setBytes:&pcfg length:sizeof(pcfg) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                if (need_legacy_plan) {
                    const auto &leg_side = (bl.gu_side.pso_plan != nil) ? bl.gu_side : bl.dn_side;
                    uint32_t pmeta[1] = {T * 8u};
                    [enc setComputePipelineState:leg_side.pso_plan];
                    [enc setBuffer:sb offset:eng->scr.r_eids atIndex:0];
                    [enc setBuffer:leg_side.exp_fid.buf offset:leg_side.exp_fid.offset atIndex:1];
                    [enc setBytes:pmeta length:sizeof(pmeta) atIndex:2];
                    [enc setBuffer:sb offset:eng->scr.moe_plan atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                if (any_f456 || need_legacy_plan) barrier();
                if (bl.gu_side.f456_mask != 0u) {
                    eng->encode_moe_f456(enc, bl.gu_side, T, true, sb, eng->scr.xr_gu, eng->scr.gu_out);
                } else {
                    eng->encode_moe_side(
                        enc, bl.gu_side, T, 8u, sb, eng->scr.xr_gu,
                        (T == 1u) ? eng->scr.r_eids : eng->scr.moe_plan, eng->scr.gu_out
                    );
                }
                barrier();
            }

            {
                [enc setComputePipelineState:eng->p_swiglu_rht512];
                [enc setBuffer:sb offset:eng->scr.gu_out atIndex:0];
                [enc setBuffer:bl.dn_s_in_all.buf offset:bl.dn_s_in_all.offset atIndex:1];
                [enc setBuffer:sb offset:eng->scr.r_eids atIndex:2];
                [enc setBuffer:sb offset:eng->scr.xr_dn atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(T * 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
            }
            if (bl.dn_side.f456_mask != 0u) {
                eng->encode_moe_f456(enc, bl.dn_side, T, false, sb, eng->scr.xr_dn, eng->scr.dn_out);
            } else {
                eng->encode_moe_side(
                    enc, bl.dn_side, T, 1u, sb, eng->scr.xr_dn,
                    (T == 1u) ? eng->scr.r_eids : eng->scr.moe_plan, eng->scr.dn_out
                );
            }
            barrier();

            {
                Q4Dims cfg{T, 0u, 0u, 0u};
                [enc setComputePipelineState:eng->p_moe_reduce];
                [enc setBuffer:sb offset:eng->scr.dn_out atIndex:0];
                [enc setBuffer:sb offset:eng->scr.r_topw atIndex:1];
                [enc setBuffer:sb offset:eng->scr.sh_dn atIndex:2];
                [enc setBuffer:sb offset:eng->scr.sh_gate atIndex:3];
                [enc setBuffer:sb offset:eng->scr.m_out atIndex:4];
                [enc setBytes:&cfg length:sizeof(cfg) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(T * 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
            }

            // 9. Post-MLP HC Combine -> h_nxt_off (+ fused final_mixer hc_norm!)
            {
                Q4Dims cfg{T, 1u, 0u, 0u};
                [enc setComputePipelineState:eng->p_hc_combine_norm];
                [enc setBuffer:sb offset:h_cur_off atIndex:0];
                [enc setBuffer:sb offset:eng->scr.m_out atIndex:1];
                [enc setBuffer:sb offset:eng->scr.hc_inj atIndex:2];
                [enc setBuffer:bm.final_mixer.hc_norm.buf offset:bm.final_mixer.hc_norm.offset atIndex:3];
                [enc setBuffer:sb offset:h_nxt_off atIndex:4];
                [enc setBuffer:sb offset:eng->scr.h_norm atIndex:5];
                [enc setBytes:&cfg length:sizeof(cfg) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(T * 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
                std::swap(h_cur_off, h_nxt_off);
            }

            // Copy wide hidden h_out -> io_wide_off AND run final_mixer concurrently!
            {
                Q4Dims cfg{T, 8192u, 8192u, 0u};
                [enc setComputePipelineState:eng->p_copy_strided];
                [enc setBuffer:sb offset:h_cur_off atIndex:0];
                [enc setBuffer:iob offset:eng->io_wide_off atIndex:1];
                [enc setBytes:&cfg length:sizeof(cfg) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(32, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            eng->encode_hc(enc, bm.final_mixer, T, sb, eng->scr.h_norm, eng->scr.h_final, eng->scr.hc_inj);
            barrier();

            if (args->logits_mode == 0u) {
                Q4Dims cfg{T, 2048u, 2048u, 0u};
                [enc setComputePipelineState:eng->p_copy_strided];
                [enc setBuffer:sb offset:eng->scr.h_final atIndex:0];
                [enc setBuffer:iob offset:eng->io_final_off atIndex:1];
                [enc setBytes:&cfg length:sizeof(cfg) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(8, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                const auto &bh = eng->lm_head;
                const bool is_draft = (args->logits_mode == 2u && bm.draft_stage_mats > 0u);
                const uint32_t st_mats = is_draft ? bm.draft_stage_mats : bh.n_mats;
                const uint32_t st_rows = is_draft ? bm.draft_stage_rows : bh.m1;
                const uint32_t out_v = is_draft ? (bh.m0 + st_rows) : bh.vocab_size;

                // Concurrent Bucket 0 + Multi-Sign RHT-2048
                {
                    Q4Dims d{T, bh.m0, 2048u, 0u};
                    id<MTLComputePipelineState> b0_st = bh.b0_is_bf16 ? eng->p_lm_bf16[T - 1u] : eng->p_lm_fp16[T - 1u];
                    [enc setComputePipelineState:b0_st];
                    [enc setBuffer:sb offset:eng->scr.h_final atIndex:0];
                    [enc setBuffer:bh.b0_dense.buf offset:bh.b0_dense.offset atIndex:1];
                    [enc setBuffer:sb offset:eng->scr.lm_y0 atIndex:2];
                    [enc setBytes:&d length:sizeof(d) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((bh.m0 + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                {
                    Q4Dims d{T, 0u, 0u, 0u};
                    [enc setComputePipelineState:eng->p_rht2048_multi];
                    [enc setBuffer:sb offset:eng->scr.h_final atIndex:0];
                    [enc setBuffer:bh.s_in.buf offset:bh.s_in.offset atIndex:1];
                    [enc setBuffer:sb offset:eng->scr.lm_xr atIndex:2];
                    [enc setBytes:&d length:sizeof(d) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(st_mats * T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                barrier();

                // DenseStage (65K prefix or full 248K)
                {
                    id<MTLComputePipelineState> st_pso = is_draft ? bm.draft_stage_pso[T - 1u] : bh.stage_pso[T - 1u];
                    const uint32_t sg = is_draft ? bm.draft_stage_sg[T - 1u] : bh.stage_sg[T - 1u];
                    const uint32_t ntg = is_draft ? bm.draft_stage_ntg[T - 1u] : bh.stage_ntg[T - 1u];
                    uint32_t meta[3] = {st_rows, st_mats, ntg};
                    [enc setComputePipelineState:st_pso];
                    [enc setBuffer:sb offset:eng->scr.lm_xr atIndex:0];
                    [enc setBuffer:bh.codes.buf offset:bh.codes.offset atIndex:1];
                    [enc setBuffer:bh.scales.buf offset:bh.scales.offset atIndex:2];
                    [enc setBuffer:bh.levels.buf offset:bh.levels.offset atIndex:3];
                    [enc setBuffer:bh.dims.buf offset:bh.dims.offset atIndex:4];
                    for (int i = 0; i < 7; ++i) {
                        [enc setBuffer:bh.luts[i].buf offset:bh.luts[i].offset atIndex:(NSUInteger)(5 + i)];
                    }
                    [enc setBytes:meta length:sizeof(meta) atIndex:12];
                    [enc setBuffer:sb offset:eng->scr.lm_y1 atIndex:13];
                    [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(sg * 32u, 1, 1)];
                    barrier();
                }

                if (is_draft) {
                    Q4Dims cfg{T, bh.m0, st_rows, 0u};
                    [enc setComputePipelineState:eng->p_concat_logits];
                    [enc setBuffer:sb offset:eng->scr.lm_y0 atIndex:0];
                    [enc setBuffer:sb offset:eng->scr.lm_y1 atIndex:1];
                    [enc setBuffer:iob offset:eng->io_logits_off atIndex:2];
                    [enc setBytes:&cfg length:sizeof(cfg) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((out_v + 255u) / 256u, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    Q4Dims cfg{T, bh.vocab_size, bh.m0, bh.m1};
                    [enc setComputePipelineState:eng->p_lm_scatter];
                    [enc setBuffer:sb offset:eng->scr.lm_y0 atIndex:0];
                    [enc setBuffer:sb offset:eng->scr.lm_y1 atIndex:1];
                    [enc setBuffer:bh.inv_perm.buf offset:bh.inv_perm.offset atIndex:2];
                    [enc setBuffer:iob offset:eng->io_logits_off atIndex:3];
                    [enc setBytes:&cfg length:sizeof(cfg) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((bh.vocab_size + 255u) / 256u, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                if (args->compute_top2 != 0u) {
                    barrier();
                    Q4Dims cfg{T, out_v, 0u, 0u};
                    [enc setComputePipelineState:eng->p_top2_prob];
                    [enc setBuffer:iob offset:eng->io_logits_off atIndex:0];
                    [enc setBuffer:iob offset:eng->io_amx_ids_off atIndex:1];
                    [enc setBuffer:iob offset:eng->io_amx_vals_off atIndex:2];
                    [enc setBytes:&cfg length:sizeof(cfg) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        eng->ctx->last_gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
        if ([cb status] == MTLCommandBufferStatusCompleted && !args->cache_only && args->logits_mode != 0u && args->compute_top2 != 0u) {
            const uint32_t *ids = (const uint32_t *)(io_base + eng->io_amx_ids_off);
            const float *prs = (const float *)(io_base + eng->io_amx_vals_off);
            for (uint32_t i = 0u; i < T * 2u; ++i) {
                args->top2_ids[i] = ids[i];
                args->top2_prob[i] = prs[i];
            }
        }
        return ([cb status] == MTLCommandBufferStatusCompleted) ? 0 : -20;
    }
}

// FUSED 1-CB Target Rollback / Commit-Tree + Concurrent MTP Cache Update!
// Target rollback/commit_tree touches ONLY target caches + rb_buf; MTP update_cache touches ONLY mtp_cache + scr + io_buf!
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
    if (do_upd && (!eng->mtp.bound || !mtp_cache || args->upd_T > 8u)) return -2;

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

        id<MTLCommandBuffer> cb = [eng->ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

        if (args->target_sync_mode == 1u) {
            int rc = q4_encode_rollback(eng, enc, target_cache, args->target_n_keep, args->target_start_pos);
            if (rc != 0) { [enc endEncoding]; return rc; }
        } else if (args->target_sync_mode == 2u) {
            int rc = q4_encode_commit_tree(
                eng, enc, target_cache, args->target_path, args->target_n_keep,
                args->target_start_pos, args->target_is_linear_prefix
            );
            if (rc != 0) { [enc endEncoding]; return rc; }
        }

        if (do_upd) {
            const uint32_t rope_off = (uint32_t)(1 + args->mtp_rope_delta);
            const uint32_t rope_start = args->mtp_start_pos + rope_off;
            q4_encode_mtp_prefix_and_kv(
                eng, enc, sb, b_tok, b_hw, b_cos, b_sin,
                c_kc, c_ks, c_kb, c_vc, c_vs, c_vb, c_qr, c_qc,
                mtp_cache, kv_idx_mode, args->upd_T, args->mtp_start_pos, rope_off, rope_start,
                true, use_gpu_tok, args->upd_token_ids
            );
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        eng->ctx->last_gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
        return ([cb status] == MTLCommandBufferStatusCompleted) ? 0 : -20;
    }
}

void q4_engine_clear_dynamic_maps(Q4NativeEngine *eng) {
    if (eng && eng->ctx) eng->ctx->clear_dynamic_maps();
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
        eng->df2 = Q4BoundDF2{};
        auto &df = eng->df2;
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

        df.fc = eng->bind_linear(desc->fc, true);
        df.hidden_norm = eng->ctx->wrap_fresh(desc->hidden_norm);
        df.norm = eng->ctx->wrap_fresh(desc->norm);
        df.mask_emb = eng->ctx->wrap_fresh(desc->mask_emb);
        df.sel_hidden_proj = eng->ctx->wrap_fresh(desc->sel_hidden_proj);
        if (df.cb_bits > 0u) {
            df.pred_w = eng->ctx->wrap_fresh(desc->pred_w);
            df.succ_w = eng->ctx->wrap_fresh(desc->succ_w);
            if (df.cb_bits < 16u) {
                df.pred_sc = eng->ctx->wrap_fresh(desc->pred_sc);
                df.pred_bi = eng->ctx->wrap_fresh(desc->pred_bi);
                df.succ_sc = eng->ctx->wrap_fresh(desc->succ_sc);
                df.succ_bi = eng->ctx->wrap_fresh(desc->succ_bi);
            }
        }
        df.wide_stage_mats = desc->wide_stage_mats;
        df.wide_stage_rows = desc->wide_stage_rows;
        if (df.wide_stage_mats > 0u) {
            df.wide_d_ids = eng->ctx->wrap_fresh(desc->wide_d_ids);
            for (int i = 0; i < 8; ++i) {
                df.wide_stage_sg[i] = desc->wide_stage_sg[i];
                df.wide_stage_ntg[i] = desc->wide_stage_ntg[i];
                df.wide_stage_pso[i] = desc->wide_stage_kname[i] ? eng->ctx->pso(desc->wide_stage_kname[i]) : nil;
                if (!df.wide_stage_pso[i]) return -4;
            }
        }
        for (uint32_t li = 0; li < df.n_layers; ++li) {
            const auto &src = desc->layers[li];
            auto &dst = df.layers[li];
            dst.input_ln = eng->ctx->wrap_fresh(src.input_layernorm);
            dst.post_ln = eng->ctx->wrap_fresh(src.post_attention_layernorm);
            dst.q_norm = eng->ctx->wrap_fresh(src.q_norm);
            dst.k_norm = eng->ctx->wrap_fresh(src.k_norm);
            dst.qkv_proj = eng->bind_linear(src.qkv_proj, true);
            dst.kv_proj = eng->bind_linear(src.kv_proj, true);
            dst.o_proj = eng->bind_linear(src.o_proj, true);
            dst.gate_up_proj = eng->bind_linear(src.gate_up_proj, true);
            dst.down_proj = eng->bind_linear(src.down_proj, true);
            if (df.conv_taps == 2u) {
                dst.att_conv_base = eng->ctx->wrap_fresh(src.att_conv_base);
                dst.att_conv_proj = eng->bind_linear(src.att_conv_proj, true);
                dst.mlp_conv_base = eng->ctx->wrap_fresh(src.mlp_conv_base);
                dst.mlp_conv_proj = eng->bind_linear(src.mlp_conv_proj, true);
            }
        }
        df.bound = true;
        return 0;
    }
}

static void q4_encode_df2_append_kv(
    Q4NativeEngine *eng,
    id<MTLComputeCommandEncoder> enc,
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
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

    // 1. fc(aux_hidden) -> df2_x_a[T, 2048] (reads directly from iob + io_aux_off!)
    eng->encode_linear(enc, df.fc, T, iob, eng->io_aux_off, sb, eng->scr.df2_x_a);
    barrier();

    // 2. hidden_norm -> df2_x_b[T, 2048]
    {
        Q4Dims cfg{T, eps_u, 0u, 0u};
        [enc setComputePipelineState:df.p_rmsnorm];
        [enc setBuffer:sb offset:eng->scr.df2_x_a atIndex:0];
        [enc setBuffer:df.hidden_norm.buf offset:df.hidden_norm.offset atIndex:1];
        [enc setBuffer:sb offset:eng->scr.df2_x_b atIndex:2];
        [enc setBytes:&cfg length:sizeof(cfg) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();
    }

    // 3. ALL 5 layers' kv_proj CONCURRENTLY -> df2_kv5[li, T, 512]!
    for (uint32_t li = 0; li < df.n_layers; ++li) {
        const NSUInteger kv_off = eng->scr.df2_kv5 + (NSUInteger)li * 8u * 512u * 2u;
        eng->encode_linear(enc, df.layers[li].kv_proj, T, sb, eng->scr.df2_x_b, sb, kv_off);
    }
    barrier();

    // 4. ALL 5 layers' k_norm + full-dim RoPE + sliding-window ring store CONCURRENTLY!
    const uint32_t rope_off = (uint32_t)((int32_t)start_pos + cache->rope_delta);
    uint32_t meta[7] = {T, start_pos, rope_off, cache->cap, cache->ring_cap, eps_u, lth_u};
    [enc setComputePipelineState:df.p_store_kv];
    for (uint32_t li = 0; li < df.n_layers; ++li) {
        const NSUInteger kv_off = eng->scr.df2_kv5 + (NSUInteger)li * 8u * 512u * 2u;
        [enc setBuffer:sb offset:kv_off atIndex:0];
        [enc setBuffer:df.layers[li].k_norm.buf offset:df.layers[li].k_norm.offset atIndex:1];
        [enc setBuffer:kr[li].buf offset:kr[li].offset atIndex:2];
        [enc setBuffer:vr[li].buf offset:vr[li].offset atIndex:3];
        [enc setBytes:meta length:sizeof(meta) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(T * 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

static void q4_encode_df2_propose(
    Q4NativeEngine *eng,
    id<MTLComputeCommandEncoder> enc,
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
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

    NSUInteger x_cur = eng->scr.df2_x_a;
    NSUInteger x_nxt = eng->scr.df2_x_b;

    // 0. Init x[0..blk-1] = [anchor_emb (GPU embed_dense OR io_ple_off), mask_emb, ...]
    {
        const uint32_t use_gpu = (use_gpu_anchor != 0u && eng->has_gpu_embed != 0) ? 1u : 0u;
        Q4Dims cfg{blk, use_gpu, (uint32_t)eng->has_gpu_rows, anchor_id};
        [enc setComputePipelineState:df.p_init_blk];
        [enc setBuffer:iob offset:eng->io_ple_off atIndex:0];
        [enc setBuffer:(eng->embed_dense.buf ? eng->embed_dense.buf : sb)
                offset:(eng->embed_dense.buf ? eng->embed_dense.offset : 0) atIndex:1];
        [enc setBuffer:(eng->embed_rows.buf ? eng->embed_rows.buf : sb)
                offset:(eng->embed_rows.buf ? eng->embed_rows.offset : 0) atIndex:2];
        [enc setBuffer:df.mask_emb.buf offset:df.mask_emb.offset atIndex:3];
        [enc setBuffer:sb offset:x_cur atIndex:4];
        [enc setBytes:&cfg length:sizeof(cfg) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(blk * 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();
    }

    const uint32_t rope_off = (uint32_t)((int32_t)seen + rope_delta);
    uint32_t qkv_meta[4] = {blk, rope_off, eps_u, lth_u};
    uint32_t sdpa_meta[7] = {blk, seen, cap, ring_cap, df.sliding_window, df.is_causal, 8u};

    for (uint32_t li = 0; li < df.n_layers; ++li) {
        const auto &bl = df.layers[li];

        {
            Q4Dims cfg{blk, eps_u, 0u, 0u};
            [enc setComputePipelineState:df.p_rmsnorm];
            [enc setBuffer:sb offset:x_cur atIndex:0];
            [enc setBuffer:bl.input_ln.buf offset:bl.input_ln.offset atIndex:1];
            [enc setBuffer:sb offset:eng->scr.df2_u atIndex:2];
            [enc setBytes:&cfg length:sizeof(cfg) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(blk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }

        NSUInteger qkv_in = eng->scr.df2_u;
        if (df.conv_taps == 2u) {
            eng->encode_linear(enc, bl.att_conv_proj, blk, sb, eng->scr.df2_u, sb, eng->scr.df2_conv_c);
            barrier();
            Q4Dims cfg{blk, 0u, 0u, 0u};
            [enc setComputePipelineState:df.p_gconv];
            [enc setBuffer:sb offset:eng->scr.df2_u atIndex:0];
            [enc setBuffer:sb offset:eng->scr.df2_conv_c atIndex:1];
            [enc setBuffer:bl.att_conv_base.buf offset:bl.att_conv_base.offset atIndex:2];
            [enc setBuffer:sb offset:x_cur atIndex:3];
            [enc setBuffer:sb offset:eng->scr.df2_u2 atIndex:4];
            [enc setBytes:&cfg length:sizeof(cfg) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(blk * 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
            qkv_in = eng->scr.df2_u2;
        }

        eng->encode_linear(enc, bl.qkv_proj, blk, sb, qkv_in, sb, eng->scr.df2_qkv);
        barrier();
        {
            [enc setComputePipelineState:df.p_prep_qkv];
            [enc setBuffer:sb offset:eng->scr.df2_qkv atIndex:0];
            [enc setBuffer:bl.q_norm.buf offset:bl.q_norm.offset atIndex:1];
            [enc setBuffer:bl.k_norm.buf offset:bl.k_norm.offset atIndex:2];
            [enc setBuffer:sb offset:eng->scr.df2_q_rot atIndex:3];
            [enc setBuffer:sb offset:eng->scr.df2_k_blk atIndex:4];
            [enc setBuffer:sb offset:eng->scr.df2_v_blk atIndex:5];
            [enc setBytes:qkv_meta length:sizeof(qkv_meta) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(blk * 18u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();
        }
        {
            [enc setComputePipelineState:df.p_sdpa_sk];
            [enc setBuffer:sb offset:eng->scr.df2_q_rot atIndex:0];
            [enc setBuffer:kr[li].buf offset:kr[li].offset atIndex:1];
            [enc setBuffer:vr[li].buf offset:vr[li].offset atIndex:2];
            [enc setBuffer:sb offset:eng->scr.df2_k_blk atIndex:3];
            [enc setBuffer:sb offset:eng->scr.df2_v_blk atIndex:4];
            [enc setBuffer:sb offset:eng->scr.o_part atIndex:5];
            [enc setBuffer:sb offset:eng->scr.lse_part atIndex:6];
            [enc setBytes:sdpa_meta length:sizeof(sdpa_meta) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(1, blk * 2u, 8) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }
        {
            Q4Dims cfg{blk, 8u, 0u, 0u};
            [enc setComputePipelineState:df.p_sdpa_merge];
            [enc setBuffer:sb offset:eng->scr.o_part atIndex:0];
            [enc setBuffer:sb offset:eng->scr.lse_part atIndex:1];
            [enc setBuffer:sb offset:eng->scr.df2_att atIndex:2];
            [enc setBytes:&cfg length:sizeof(cfg) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(blk * 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();
        }
        eng->encode_linear(enc, bl.o_proj, blk, sb, eng->scr.df2_att, sb, eng->scr.df2_u);
        barrier();

        if (df.conv_taps == 2u) {
            Q4Dims cfg{blk, 1u, 1u, 0u};
            [enc setComputePipelineState:df.p_gconv];
            [enc setBuffer:sb offset:eng->scr.df2_u atIndex:0];
            [enc setBuffer:sb offset:eng->scr.df2_conv_c atIndex:1];
            [enc setBuffer:bl.att_conv_base.buf offset:bl.att_conv_base.offset atIndex:2];
            [enc setBuffer:sb offset:x_cur atIndex:3];
            [enc setBuffer:sb offset:x_nxt atIndex:4];
            [enc setBytes:&cfg length:sizeof(cfg) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(blk * 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            Q4Dims cfg{blk * 2048u, 0u, 0u, 0u};
            [enc setComputePipelineState:df.p_res_add];
            [enc setBuffer:sb offset:x_cur atIndex:0];
            [enc setBuffer:sb offset:eng->scr.df2_u atIndex:1];
            [enc setBuffer:sb offset:x_nxt atIndex:2];
            [enc setBytes:&cfg length:sizeof(cfg) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(blk * 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        barrier();
        std::swap(x_cur, x_nxt);

        {
            Q4Dims cfg{blk, eps_u, 0u, 0u};
            [enc setComputePipelineState:df.p_rmsnorm];
            [enc setBuffer:sb offset:x_cur atIndex:0];
            [enc setBuffer:bl.post_ln.buf offset:bl.post_ln.offset atIndex:1];
            [enc setBuffer:sb offset:eng->scr.df2_u atIndex:2];
            [enc setBytes:&cfg length:sizeof(cfg) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(blk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }
        NSUInteger mlp_in = eng->scr.df2_u;
        if (df.conv_taps == 2u) {
            eng->encode_linear(enc, bl.mlp_conv_proj, blk, sb, eng->scr.df2_u, sb, eng->scr.df2_conv_c);
            barrier();
            Q4Dims cfg{blk, 0u, 0u, 0u};
            [enc setComputePipelineState:df.p_gconv];
            [enc setBuffer:sb offset:eng->scr.df2_u atIndex:0];
            [enc setBuffer:sb offset:eng->scr.df2_conv_c atIndex:1];
            [enc setBuffer:bl.mlp_conv_base.buf offset:bl.mlp_conv_base.offset atIndex:2];
            [enc setBuffer:sb offset:x_cur atIndex:3];
            [enc setBuffer:sb offset:eng->scr.df2_u2 atIndex:4];
            [enc setBytes:&cfg length:sizeof(cfg) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(blk * 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
            mlp_in = eng->scr.df2_u2;
        }
        eng->encode_linear(enc, bl.gate_up_proj, blk, sb, mlp_in, sb, eng->scr.df2_gu);
        barrier();
        {
            Q4Dims cfg{blk, df.inter_size, 0u, 0u};
            [enc setComputePipelineState:df.p_swiglu];
            [enc setBuffer:sb offset:eng->scr.df2_gu atIndex:0];
            [enc setBuffer:sb offset:eng->scr.df2_mid atIndex:1];
            [enc setBytes:&cfg length:sizeof(cfg) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((blk * df.inter_size + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }
        eng->encode_linear(enc, bl.down_proj, blk, sb, eng->scr.df2_mid, sb, eng->scr.df2_u);
        barrier();
        if (df.conv_taps == 2u) {
            Q4Dims cfg{blk, 1u, 1u, 0u};
            [enc setComputePipelineState:df.p_gconv];
            [enc setBuffer:sb offset:eng->scr.df2_u atIndex:0];
            [enc setBuffer:sb offset:eng->scr.df2_conv_c atIndex:1];
            [enc setBuffer:bl.mlp_conv_base.buf offset:bl.mlp_conv_base.offset atIndex:2];
            [enc setBuffer:sb offset:x_cur atIndex:3];
            [enc setBuffer:sb offset:x_nxt atIndex:4];
            [enc setBytes:&cfg length:sizeof(cfg) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(blk * 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            Q4Dims cfg{blk * 2048u, 0u, 0u, 0u};
            [enc setComputePipelineState:df.p_res_add];
            [enc setBuffer:sb offset:x_cur atIndex:0];
            [enc setBuffer:sb offset:eng->scr.df2_u atIndex:1];
            [enc setBuffer:sb offset:x_nxt atIndex:2];
            [enc setBytes:&cfg length:sizeof(cfg) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(blk * 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        barrier();
        std::swap(x_cur, x_nxt);
    }

    const NSUInteger pred_in_off = x_cur + 2048u * 2u;
    {
        Q4Dims cfg{gamma, eps_u, 0u, 0u};
        [enc setComputePipelineState:df.p_rmsnorm];
        [enc setBuffer:sb offset:pred_in_off atIndex:0];
        [enc setBuffer:df.norm.buf offset:df.norm.offset atIndex:1];
        [enc setBuffer:sb offset:eng->scr.h_final atIndex:2];
        [enc setBytes:&cfg length:sizeof(cfg) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(gamma, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();
    }

    const auto &bh = eng->lm_head;
    const bool is_wide = (df.wide_stage_mats > 0u);
    const uint32_t st_mats = is_wide ? df.wide_stage_mats : bh.n_mats;
    const uint32_t st_rows = is_wide ? df.wide_stage_rows : bh.m1;
    const uint32_t out_v = is_wide ? (bh.m0 + st_rows) : bh.vocab_size;

    {
        Q4Dims d{gamma, bh.m0, 2048u, 0u};
        id<MTLComputePipelineState> b0_st = bh.b0_is_bf16 ? eng->p_lm_bf16[gamma - 1u] : eng->p_lm_fp16[gamma - 1u];
        [enc setComputePipelineState:b0_st];
        [enc setBuffer:sb offset:eng->scr.h_final atIndex:0];
        [enc setBuffer:bh.b0_dense.buf offset:bh.b0_dense.offset atIndex:1];
        [enc setBuffer:sb offset:eng->scr.lm_y0 atIndex:2];
        [enc setBytes:&d length:sizeof(d) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((bh.m0 + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    {
        Q4Dims d{gamma, 0u, 0u, 0u};
        [enc setComputePipelineState:eng->p_rht2048_multi];
        [enc setBuffer:sb offset:eng->scr.h_final atIndex:0];
        [enc setBuffer:bh.s_in.buf offset:bh.s_in.offset atIndex:1];
        [enc setBuffer:sb offset:eng->scr.lm_xr atIndex:2];
        [enc setBytes:&d length:sizeof(d) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(st_mats * gamma, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    {
        Q4Dims d{gamma, 256u, 2048u, 0u};
        [enc setComputePipelineState:eng->p_bf16[gamma - 1u]];
        [enc setBuffer:sb offset:eng->scr.h_final atIndex:0];
        [enc setBuffer:df.sel_hidden_proj.buf offset:df.sel_hidden_proj.offset atIndex:1];
        [enc setBuffer:sb offset:eng->scr.df2_hsel atIndex:2];
        [enc setBytes:&d length:sizeof(d) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    barrier();

    {
        id<MTLComputePipelineState> st_pso = is_wide ? df.wide_stage_pso[gamma - 1u] : bh.stage_pso[gamma - 1u];
        const uint32_t sg = is_wide ? df.wide_stage_sg[gamma - 1u] : bh.stage_sg[gamma - 1u];
        const uint32_t ntg = is_wide ? df.wide_stage_ntg[gamma - 1u] : bh.stage_ntg[gamma - 1u];
        uint32_t meta[3] = {st_rows, st_mats, ntg};
        [enc setComputePipelineState:st_pso];
        [enc setBuffer:sb offset:eng->scr.lm_xr atIndex:0];
        [enc setBuffer:bh.codes.buf offset:bh.codes.offset atIndex:1];
        [enc setBuffer:bh.scales.buf offset:bh.scales.offset atIndex:2];
        [enc setBuffer:bh.levels.buf offset:bh.levels.offset atIndex:3];
        [enc setBuffer:bh.dims.buf offset:bh.dims.offset atIndex:4];
        for (int i = 0; i < 7; ++i) {
            [enc setBuffer:bh.luts[i].buf offset:bh.luts[i].offset atIndex:(NSUInteger)(5 + i)];
        }
        [enc setBytes:meta length:sizeof(meta) atIndex:12];
        [enc setBuffer:sb offset:eng->scr.lm_y1 atIndex:13];
        [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(sg * 32u, 1, 1)];
        barrier();
    }
    if (is_wide) {
        Q4Dims cfg{gamma, bh.m0, st_rows, 0u};
        [enc setComputePipelineState:eng->p_concat_logits];
        [enc setBuffer:sb offset:eng->scr.lm_y0 atIndex:0];
        [enc setBuffer:sb offset:eng->scr.lm_y1 atIndex:1];
        [enc setBuffer:iob offset:eng->io_logits_off atIndex:2];
        [enc setBytes:&cfg length:sizeof(cfg) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((out_v + 255u) / 256u, gamma, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        Q4Dims cfg{gamma, bh.vocab_size, bh.m0, bh.m1};
        [enc setComputePipelineState:eng->p_lm_scatter];
        [enc setBuffer:sb offset:eng->scr.lm_y0 atIndex:0];
        [enc setBuffer:sb offset:eng->scr.lm_y1 atIndex:1];
        [enc setBuffer:bh.inv_perm.buf offset:bh.inv_perm.offset atIndex:2];
        [enc setBuffer:iob offset:eng->io_logits_off atIndex:3];
        [enc setBytes:&cfg length:sizeof(cfg) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((bh.vocab_size + 255u) / 256u, gamma, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    barrier();

    {
        Q4Dims cfg{gamma, out_v, 64u, 0u};
        [enc setComputePipelineState:df.p_tk_part];
        [enc setBuffer:iob offset:eng->io_logits_off atIndex:0];
        [enc setBuffer:sb offset:eng->scr.df2_tk_ids atIndex:1];
        [enc setBuffer:sb offset:eng->scr.df2_tk_vals atIndex:2];
        [enc setBytes:&cfg length:sizeof(cfg) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(64, gamma, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();
    }
    {
        uint32_t mmeta[5] = {gamma, 1024u, is_wide ? 1u : 0u, om_u, sc_u};
        [enc setComputePipelineState:df.p_tk_merge];
        [enc setBuffer:sb offset:eng->scr.df2_tk_ids atIndex:0];
        [enc setBuffer:sb offset:eng->scr.df2_tk_vals atIndex:1];
        [enc setBuffer:(is_wide ? df.wide_d_ids.buf : sb) offset:(is_wide ? df.wide_d_ids.offset : 0) atIndex:2];
        [enc setBuffer:sb offset:eng->scr.df2_cand_ids atIndex:3];
        [enc setBuffer:sb offset:eng->scr.df2_unary atIndex:4];
        [enc setBytes:mmeta length:sizeof(mmeta) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(gamma, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        barrier();
    }
    {
        uint32_t lmeta[3] = {gamma, anchor_id, df.cb_bits};
        id<MTLBuffer> psc = df.pred_sc.buf ? df.pred_sc.buf : sb;
        id<MTLBuffer> pbi = df.pred_bi.buf ? df.pred_bi.buf : sb;
        id<MTLBuffer> ssc = df.succ_sc.buf ? df.succ_sc.buf : sb;
        id<MTLBuffer> sbi = df.succ_bi.buf ? df.succ_bi.buf : sb;
        [enc setComputePipelineState:df.p_lattice];
        [enc setBuffer:sb offset:eng->scr.df2_hsel atIndex:0];
        [enc setBuffer:sb offset:eng->scr.df2_cand_ids atIndex:1];
        [enc setBuffer:sb offset:eng->scr.df2_unary atIndex:2];
        [enc setBuffer:df.pred_w.buf offset:df.pred_w.offset atIndex:3];
        [enc setBuffer:psc offset:(df.pred_sc.buf ? df.pred_sc.offset : 0) atIndex:4];
        [enc setBuffer:pbi offset:(df.pred_bi.buf ? df.pred_bi.offset : 0) atIndex:5];
        [enc setBuffer:df.succ_w.buf offset:df.succ_w.offset atIndex:6];
        [enc setBuffer:ssc offset:(df.succ_sc.buf ? df.succ_sc.offset : 0) atIndex:7];
        [enc setBuffer:sbi offset:(df.succ_bi.buf ? df.succ_bi.offset : 0) atIndex:8];
        [enc setBuffer:sb offset:eng->scr.df2_scores atIndex:9];
        [enc setBytes:lmeta length:sizeof(lmeta) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(gamma, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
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

        id<MTLCommandBuffer> cb = [eng->ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        q4_encode_df2_append_kv(eng, enc, sb, iob, kr, vr, cache, T, start_pos, eps_u, lth_u);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        eng->ctx->last_gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
        return ([cb status] == MTLCommandBufferStatusCompleted) ? 0 : -10;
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

        id<MTLCommandBuffer> cb = [eng->ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        q4_encode_df2_propose(
            eng, enc, sb, iob, kr, vr,
            cache->seen, cache->cap, cache->ring_cap, cache->rope_delta,
            blk, args->anchor_id, use_gpu ? 1u : 0u, eps_u, lth_u, om_u, sc_u
        );
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        eng->ctx->last_gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
        if ([cb status] != MTLCommandBufferStatusCompleted) return -20;

        const uint8_t *sb_ptr = (const uint8_t *)[sb contents];
        std::memcpy(args->cand_ids_out, sb_ptr + eng->scr.df2_cand_ids, (size_t)gamma * 16u * sizeof(int32_t));
        std::memcpy(args->scores_out, sb_ptr + eng->scr.df2_scores, (size_t)gamma * 16u * 16u * sizeof(float));
        return 0;
    }
}

// FUSED 1-CB DFlash2 Sync + Propose:
// Runs target rollback (100% concurrent!) + df2_append_kv (directly from io_aux_off!) + df2_propose (GPU embed lookup!)
// in ONE SINGLE Metal 4 Command Buffer -> 0.00 ms rollback, 0 MLX ops, 1 GPU wakeup!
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

        id<MTLCommandBuffer> cb = [eng->ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

        // A. Target rollback runs 100% CONCURRENTLY with DFlash2 append + propose (zero shared buffers!)
        if (args->do_rollback != 0u) {
            int rc = q4_encode_rollback(eng, enc, target_cache, n_keep, args->start_pos);
            if (rc != 0) { [enc endEncoding]; return rc; }
        }

        // B. DFlash2 append_kv directly from io_aux_off -> barrier -> DFlash2 propose!
        q4_encode_df2_append_kv(eng, enc, sb, iob, kr, vr, df2_cache, n_keep, args->start_pos, eps_u, lth_u);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        q4_encode_df2_propose(
            eng, enc, sb, iob, kr, vr,
            args->start_pos + n_keep, df2_cache->cap, df2_cache->ring_cap, df2_cache->rope_delta,
            blk, args->anchor_id, use_gpu ? 1u : 0u, eps_u, lth_u, om_u, sc_u
        );

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        eng->ctx->last_gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
        if ([cb status] != MTLCommandBufferStatusCompleted) return -20;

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
    if (!eng || !eng->model_bound || eng->n_layers == 0u || !cache || !out_ms_16 || T == 0u || T > 8u) return -1;
    const int kv_idx_mode = (cache->kv_bits == 0u) ? 0 : (cache->kv_bits == 8u ? 1 : (cache->kv_bits == 4u ? 2 : -1));
    if (kv_idx_mode < 0) return -2;
    @autoreleasepool {
        const uint32_t end_pos = start_pos + T;
        const uint32_t n_groups = end_pos / eng->indexer_gs;
        if (n_groups > eng->scr.max_groups_cap) {
            eng->scr.build(std::max<uint32_t>(n_groups, eng->scr.max_groups_cap * 2u), eng->lm_head.m0, eng->lm_head.m1, eng->lm_head.n_mats);
        }
        id<MTLBuffer> sb = eng->ctx->ensure_scratch(eng->scr.total_bytes);
        id<MTLBuffer> iob = eng->io_buf;
        if (!sb || !iob) return -3;
        for (int i = 0; i < 16; ++i) out_ms_16[i] = 0.0;

        auto time_cb = [&](auto &&fn) -> double {
            id<MTLCommandBuffer> cb = [eng->ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            fn(enc);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            return ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
        };

        // 0: 80x HC dn (Q8 [260, 8192])
        out_ms_16[0] = time_cb([&](id<MTLComputeCommandEncoder> enc) {
            for (uint32_t li = 0; li < eng->n_layers; ++li) {
                eng->encode_linear(enc, eng->layers[li].attn_hc.dn, T, sb, eng->scr.h_norm, sb, eng->scr.hc_dn);
                eng->encode_linear(enc, eng->layers[li].mlp_hc.dn, T, sb, eng->scr.h_norm, sb, eng->scr.hc_dn);
            }
        });
        // 1: 80x HC up+mix (Q8 [8192, 256])
        out_ms_16[1] = time_cb([&](id<MTLComputeCommandEncoder> enc) {
            for (uint32_t li = 0; li < eng->n_layers; ++li) {
                for (const auto *hc : {&eng->layers[li].attn_hc, &eng->layers[li].mlp_hc}) {
                    Q4Dims cfg{hc->dn.M, hc->use_combine, 0u, 0u};
                    [enc setComputePipelineState:eng->p_hc_upmix_q8[T - 1u]];
                    [enc setBuffer:sb offset:eng->scr.hc_dn atIndex:0];
                    [enc setBuffer:hc->up.w0.buf offset:hc->up.w0.offset atIndex:1];
                    [enc setBuffer:hc->up.w1.buf offset:hc->up.w1.offset atIndex:2];
                    [enc setBuffer:hc->up.w2.buf offset:hc->up.w2.offset atIndex:3];
                    [enc setBuffer:sb offset:eng->scr.h_norm atIndex:4];
                    [enc setBuffer:sb offset:eng->scr.h_in atIndex:5];
                    [enc setBuffer:sb offset:eng->scr.hc_inj atIndex:6];
                    [enc setBytes:&cfg length:sizeof(cfg) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            }
        });
        // 2: 80x HC combine_norm
        out_ms_16[2] = time_cb([&](id<MTLComputeCommandEncoder> enc) {
            Q4Dims cfg{T, 1u, 0u, 0u};
            [enc setComputePipelineState:eng->p_hc_combine_norm];
            for (uint32_t li = 0; li < eng->n_layers; ++li) {
                const auto &bl = eng->layers[li];
                [enc setBuffer:sb offset:eng->scr.h_a atIndex:0];
                [enc setBuffer:sb offset:eng->scr.a_out atIndex:1];
                [enc setBuffer:sb offset:eng->scr.hc_inj atIndex:2];
                [enc setBuffer:bl.mlp_hc.hc_norm.buf offset:bl.mlp_hc.hc_norm.offset atIndex:3];
                [enc setBuffer:sb offset:eng->scr.h_b atIndex:4];
                [enc setBuffer:sb offset:eng->scr.h_norm atIndex:5];
                [enc setBytes:&cfg length:sizeof(cfg) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(T * 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setBuffer:bl.attn_hc.hc_norm.buf offset:bl.attn_hc.hc_norm.offset atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(T * 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        });
        // 3: 30x GDN qkvz
        out_ms_16[3] = time_cb([&](id<MTLComputeCommandEncoder> enc) {
            for (uint32_t li = 0; li < eng->n_layers; ++li) {
                if (!eng->layers[li].is_full_attn)
                    eng->encode_linear(enc, eng->layers[li].gdn_qkvz, T, sb, eng->scr.h_in, sb, eng->scr.qkvz);
            }
        });
        // 4: 30x GDN out_proj
        out_ms_16[4] = time_cb([&](id<MTLComputeCommandEncoder> enc) {
            for (uint32_t li = 0; li < eng->n_layers; ++li) {
                if (!eng->layers[li].is_full_attn)
                    eng->encode_linear(enc, eng->layers[li].gdn_out_proj, T, sb, eng->scr.core, sb, eng->scr.a_out);
            }
        });
        // 5: 30x GDN step (state R/W) + pre + post
        out_ms_16[5] = time_cb([&](id<MTLComputeCommandEncoder> enc) {
            for (uint32_t li = 0; li < eng->n_layers; ++li) {
                const auto &bl = eng->layers[li];
                if (bl.is_full_attn) continue;
                auto c_gr = eng->ctx->wrap(cache->gdn_rec[li], true);
                auto c_gc = eng->ctx->wrap(cache->gdn_conv[li], true);
                Q4Dims d{T, 64u, 2048u, 0u};
                [enc setComputePipelineState:eng->p_bf16[T - 1u]];
                [enc setBuffer:sb offset:eng->scr.h_in atIndex:0];
                [enc setBuffer:bl.gdn_in_proj_ab.buf offset:bl.gdn_in_proj_ab.offset atIndex:1];
                [enc setBuffer:sb offset:eng->scr.ab atIndex:2];
                [enc setBytes:&d length:sizeof(d) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                Q4Dims pc{T, bl.gdn_qkvz.M, 0u, 0u};
                [enc setComputePipelineState:eng->p_gdn_pre];
                [enc setBuffer:sb offset:eng->scr.qkvz atIndex:0];
                [enc setBuffer:c_gc.buf offset:c_gc.offset atIndex:1];
                [enc setBuffer:bl.gdn_conv_w.buf offset:bl.gdn_conv_w.offset atIndex:2];
                [enc setBuffer:sb offset:eng->scr.x_gdn atIndex:3];
                [enc setBuffer:sb offset:0 atIndex:4];
                [enc setBuffer:sb offset:0 atIndex:5];
                [enc setBytes:&pc length:sizeof(pc) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                Q4Dims sc{T, 0u, 0u, 0u};
                [enc setComputePipelineState:eng->p_gdn_step];
                [enc setBuffer:sb offset:eng->scr.x_gdn atIndex:0];
                [enc setBuffer:sb offset:eng->scr.ab atIndex:1];
                [enc setBuffer:bl.gdn_A_exp_neg.buf offset:bl.gdn_A_exp_neg.offset atIndex:2];
                [enc setBuffer:bl.gdn_dt_bias.buf offset:bl.gdn_dt_bias.offset atIndex:3];
                [enc setBuffer:c_gr.buf offset:c_gr.offset atIndex:4];
                [enc setBuffer:sb offset:eng->scr.y_gdn atIndex:5];
                [enc setBuffer:c_gr.buf offset:c_gr.offset atIndex:6];
                [enc setBytes:&sc length:sizeof(sc) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(1, 16, 32) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                Q4Dims poc{T, bl.gdn_qkvz.M, 8192u, (uint32_t)bl.gdn_gate_sigmoid};
                [enc setComputePipelineState:eng->p_gdn_post];
                [enc setBuffer:sb offset:eng->scr.y_gdn atIndex:0];
                [enc setBuffer:sb offset:eng->scr.qkvz atIndex:1];
                [enc setBuffer:bl.gdn_norm_w.buf offset:bl.gdn_norm_w.offset atIndex:2];
                [enc setBuffer:sb offset:eng->scr.core atIndex:3];
                [enc setBytes:&poc length:sizeof(poc) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(T * 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        });
        // 6: 10x QSA q_proj + kv_idx + o_proj
        out_ms_16[6] = time_cb([&](id<MTLComputeCommandEncoder> enc) {
            for (uint32_t li = 0; li < eng->n_layers; ++li) {
                const auto &bl = eng->layers[li];
                if (!bl.is_full_attn) continue;
                eng->encode_linear(enc, bl.qsa_q_proj, T, sb, eng->scr.h_in, sb, eng->scr.q_raw);
                Q4Dims d{T, 1664u, 2048u, 0u};
                [enc setComputePipelineState:eng->p_bf16[T - 1u]];
                [enc setBuffer:sb offset:eng->scr.h_in atIndex:0];
                [enc setBuffer:bl.qsa_kv_idx_w.buf offset:bl.qsa_kv_idx_w.offset atIndex:1];
                [enc setBuffer:sb offset:eng->scr.kv_idx atIndex:2];
                [enc setBytes:&d length:sizeof(d) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((1664u + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                eng->encode_linear(enc, bl.qsa_o_proj, T, sb, eng->scr.attn_gated, sb, eng->scr.a_out);
            }
        });
        const bool is_sparse = (end_pos > eng->indexer_budget);
        const uint32_t keep = std::min<uint32_t>(eng->indexer_budget / eng->indexer_gs, n_groups);
        if (is_sparse) {
            // 7: 10x QSA indexer score
            out_ms_16[7] = time_cb([&](id<MTLComputeCommandEncoder> enc) {
                for (uint32_t li = 0; li < eng->n_layers; ++li) {
                    if (!eng->layers[li].is_full_attn) continue;
                    auto c_qc = eng->ctx->wrap(cache->qsa_k_cmp[li], true);
                    Q4Dims cfg{T, start_pos, n_groups, 0u};
                    [enc setComputePipelineState:eng->p_qsa_score];
                    [enc setBuffer:sb offset:eng->scr.iq_rot atIndex:0];
                    [enc setBuffer:c_qc.buf offset:c_qc.offset atIndex:1];
                    [enc setBuffer:sb offset:eng->scr.qsa_scores atIndex:2];
                    [enc setBytes:&cfg length:sizeof(cfg) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((n_groups + 31u) / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            });
            // 8: 10x QSA radix top-K
            out_ms_16[8] = time_cb([&](id<MTLComputeCommandEncoder> enc) {
                for (uint32_t li = 0; li < eng->n_layers; ++li) {
                    if (!eng->layers[li].is_full_attn) continue;
                    Q4Dims cfg{T, n_groups, keep, 0u};
                    [enc setComputePipelineState:eng->p_qsa_topk];
                    [enc setBuffer:sb offset:eng->scr.qsa_scores atIndex:0];
                    [enc setBuffer:sb offset:eng->scr.group_ids atIndex:1];
                    [enc setBytes:&cfg length:sizeof(cfg) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            });
        }
        // 9: 10x QSA split-K SDPA + merge
        out_ms_16[9] = time_cb([&](id<MTLComputeCommandEncoder> enc) {
            for (uint32_t li = 0; li < eng->n_layers; ++li) {
                if (!eng->layers[li].is_full_attn) continue;
                auto c_kc = eng->ctx->wrap(cache->k_cache[li], true);
                auto c_vc = eng->ctx->wrap(cache->v_cache[li], true);
                LamqBufRef c_ks{sb,0,0}, c_kb{sb,0,0}, c_vs{sb,0,0}, c_vb{sb,0,0};
                if (cache->kv_bits != 0u) {
                    c_ks = eng->ctx->wrap(cache->k_scale[li], true); c_kb = eng->ctx->wrap(cache->k_bias[li], true);
                    c_vs = eng->ctx->wrap(cache->v_scale[li], true); c_vb = eng->ctx->wrap(cache->v_bias[li], true);
                }
                uint32_t meta[8] = {T, start_pos, cache->cap, 8u, keep, 0u, 0u, 0u};
                [enc setComputePipelineState:(is_sparse ? eng->p_qsa_sparse_sdpa[kv_idx_mode] : eng->p_qsa_dense_sdpa[kv_idx_mode])];
                [enc setBuffer:sb offset:eng->scr.q_rot atIndex:0];
                [enc setBuffer:c_kc.buf offset:c_kc.offset atIndex:1]; [enc setBuffer:c_ks.buf offset:c_ks.offset atIndex:2]; [enc setBuffer:c_kb.buf offset:c_kb.offset atIndex:3];
                [enc setBuffer:c_vc.buf offset:c_vc.offset atIndex:4]; [enc setBuffer:c_vs.buf offset:c_vs.offset atIndex:5]; [enc setBuffer:c_vb.buf offset:c_vb.offset atIndex:6];
                [enc setBuffer:sb offset:eng->scr.group_ids atIndex:7]; [enc setBuffer:sb offset:eng->scr.o_part atIndex:8]; [enc setBuffer:sb offset:eng->scr.lse_part atIndex:9];
                [enc setBytes:meta length:sizeof(meta) atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake(1, T * 2u, 8u) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                Q4Dims mcfg{T, 8u, 0u, 0u};
                [enc setComputePipelineState:eng->p_qsa_merge_gate];
                [enc setBuffer:sb offset:eng->scr.o_part atIndex:0];
                [enc setBuffer:sb offset:eng->scr.lse_part atIndex:1];
                [enc setBuffer:sb offset:eng->scr.gate atIndex:2];
                [enc setBuffer:sb offset:eng->scr.attn_gated atIndex:3];
                [enc setBytes:&mcfg length:sizeof(mcfg) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(T * 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        });
        // 10: 40x Shared Expert + Router + RHT2048 + Reduce
        out_ms_16[10] = time_cb([&](id<MTLComputeCommandEncoder> enc) {
            for (uint32_t li = 0; li < eng->n_layers; ++li) {
                const auto &bl = eng->layers[li];
                eng->encode_linear(enc, bl.sh_gu, T, sb, eng->scr.h_in, sb, eng->scr.sh_gu);
                eng->encode_linear(enc, bl.sh_dn, T, sb, eng->scr.sh_mid, sb, eng->scr.sh_dn);
                [enc setComputePipelineState:(bl.router_w_bf16 ? eng->p_router_bf16[T - 1u] : eng->p_router_f32[T - 1u])];
                [enc setBuffer:sb offset:eng->scr.h_in atIndex:0]; [enc setBuffer:bl.router_w.buf offset:bl.router_w.offset atIndex:1]; [enc setBuffer:sb offset:eng->scr.r_logits atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:eng->p_rht2048];
                [enc setBuffer:sb offset:eng->scr.h_in atIndex:0]; [enc setBuffer:bl.gu_s_in.buf offset:bl.gu_s_in.offset atIndex:1]; [enc setBuffer:sb offset:eng->scr.xr_gu atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        });
        // Seed valid router eids & plan from layer 0 so MoE GU/DN profile real active experts!
        time_cb([&](id<MTLComputeCommandEncoder> enc) {
            const auto &bl = eng->layers[0];
            [enc setComputePipelineState:eng->p_router_top8];
            [enc setBuffer:sb offset:eng->scr.r_logits atIndex:0]; [enc setBuffer:sb offset:eng->scr.r_eids atIndex:1]; [enc setBuffer:sb offset:eng->scr.r_topw atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (T > 1u && bl.gu_side.pso_plan != nil) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                uint32_t pm[1] = {T * 8u};
                [enc setComputePipelineState:bl.gu_side.pso_plan];
                [enc setBuffer:sb offset:eng->scr.r_eids atIndex:0]; [enc setBuffer:bl.gu_side.exp_fid.buf offset:bl.gu_side.exp_fid.offset atIndex:1];
                [enc setBytes:pm length:sizeof(pm) atIndex:2]; [enc setBuffer:sb offset:eng->scr.moe_plan atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        });
        // 11: 40x MoE GU
        out_ms_16[11] = time_cb([&](id<MTLComputeCommandEncoder> enc) {
            for (uint32_t li = 0; li < eng->n_layers; ++li) {
                const auto &bl = eng->layers[li];
                if (bl.gu_side.f456_mask != 0u) {
                    Q4Dims pcfg{T * 8u, bl.gu_side.f456_mask, bl.dn_side.f456_mask, 0u};
                    [enc setComputePipelineState:eng->p_moe_plan_f456];
                    [enc setBuffer:sb offset:eng->scr.r_eids atIndex:0];
                    [enc setBuffer:bl.gu_side.exp_fid.buf offset:bl.gu_side.exp_fid.offset atIndex:1];
                    [enc setBuffer:bl.dn_side.exp_fid.buf offset:bl.dn_side.exp_fid.offset atIndex:2];
                    [enc setBuffer:sb offset:eng->scr.moe_f456_plan atIndex:3];
                    [enc setBytes:&pcfg length:sizeof(pcfg) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    eng->encode_moe_f456(enc, bl.gu_side, T, true, sb, eng->scr.xr_gu, eng->scr.gu_out);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                } else {
                    eng->encode_moe_side(enc, bl.gu_side, T, 8u, sb, eng->scr.xr_gu,
                        (T == 1u) ? eng->scr.r_eids : eng->scr.moe_plan, eng->scr.gu_out);
                }
            }
        });
        // 12: 40x SwiGLU + RHT-512
        out_ms_16[12] = time_cb([&](id<MTLComputeCommandEncoder> enc) {
            for (uint32_t li = 0; li < eng->n_layers; ++li) {
                [enc setComputePipelineState:eng->p_swiglu_rht512];
                [enc setBuffer:sb offset:eng->scr.gu_out atIndex:0];
                [enc setBuffer:eng->layers[li].dn_s_in_all.buf offset:eng->layers[li].dn_s_in_all.offset atIndex:1];
                [enc setBuffer:sb offset:eng->scr.r_eids atIndex:2];
                [enc setBuffer:sb offset:eng->scr.xr_dn atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(T * 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        });
        // 13: 40x MoE DN
        out_ms_16[13] = time_cb([&](id<MTLComputeCommandEncoder> enc) {
            for (uint32_t li = 0; li < eng->n_layers; ++li) {
                const auto &bl = eng->layers[li];
                if (bl.dn_side.f456_mask != 0u) {
                    Q4Dims pcfg{T * 8u, bl.gu_side.f456_mask, bl.dn_side.f456_mask, 0u};
                    [enc setComputePipelineState:eng->p_moe_plan_f456];
                    [enc setBuffer:sb offset:eng->scr.r_eids atIndex:0];
                    [enc setBuffer:bl.gu_side.exp_fid.buf offset:bl.gu_side.exp_fid.offset atIndex:1];
                    [enc setBuffer:bl.dn_side.exp_fid.buf offset:bl.dn_side.exp_fid.offset atIndex:2];
                    [enc setBuffer:sb offset:eng->scr.moe_f456_plan atIndex:3];
                    [enc setBytes:&pcfg length:sizeof(pcfg) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    eng->encode_moe_f456(enc, bl.dn_side, T, false, sb, eng->scr.xr_dn, eng->scr.dn_out);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                } else {
                    eng->encode_moe_side(enc, bl.dn_side, T, 1u, sb, eng->scr.xr_dn,
                        (T == 1u) ? eng->scr.r_eids : eng->scr.moe_plan, eng->scr.dn_out);
                }
            }
        });
        // 14: LM Head (final_mixer + b0 + rht + DenseStage 248K + scatter + argmax)
        out_ms_16[14] = time_cb([&](id<MTLComputeCommandEncoder> enc) {
            const auto &bh = eng->lm_head;
            eng->encode_hc(enc, eng->final_mixer, T, sb, eng->scr.h_norm, eng->scr.h_final, eng->scr.hc_inj);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            {
                Q4Dims d{T, bh.m0, 2048u, 0u};
                [enc setComputePipelineState:(bh.b0_is_bf16 ? eng->p_lm_bf16[T - 1u] : eng->p_lm_fp16[T - 1u])];
                [enc setBuffer:sb offset:eng->scr.h_final atIndex:0]; [enc setBuffer:bh.b0_dense.buf offset:bh.b0_dense.offset atIndex:1];
                [enc setBuffer:sb offset:eng->scr.lm_y0 atIndex:2]; [enc setBytes:&d length:sizeof(d) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((bh.m0 + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            {
                Q4Dims d{T, 0u, 0u, 0u};
                [enc setComputePipelineState:eng->p_rht2048_multi];
                [enc setBuffer:sb offset:eng->scr.h_final atIndex:0]; [enc setBuffer:bh.s_in.buf offset:bh.s_in.offset atIndex:1];
                [enc setBuffer:sb offset:eng->scr.lm_xr atIndex:2]; [enc setBytes:&d length:sizeof(d) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(bh.n_mats * T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            {
                const uint32_t sg = bh.stage_sg[T - 1u], ntg = bh.stage_ntg[T - 1u];
                uint32_t meta[3] = {bh.m1, bh.n_mats, ntg};
                [enc setComputePipelineState:bh.stage_pso[T - 1u]];
                [enc setBuffer:sb offset:eng->scr.lm_xr atIndex:0];
                [enc setBuffer:bh.codes.buf offset:bh.codes.offset atIndex:1]; [enc setBuffer:bh.scales.buf offset:bh.scales.offset atIndex:2];
                [enc setBuffer:bh.levels.buf offset:bh.levels.offset atIndex:3]; [enc setBuffer:bh.dims.buf offset:bh.dims.offset atIndex:4];
                for (int i = 0; i < 7; ++i) [enc setBuffer:bh.luts[i].buf offset:bh.luts[i].offset atIndex:(NSUInteger)(5 + i)];
                [enc setBytes:meta length:sizeof(meta) atIndex:12]; [enc setBuffer:sb offset:eng->scr.lm_y1 atIndex:13];
                [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(sg * 32u, 1, 1)];
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            {
                Q4Dims cfg{T, bh.vocab_size, bh.m0, bh.m1};
                [enc setComputePipelineState:eng->p_lm_scatter];
                [enc setBuffer:sb offset:eng->scr.lm_y0 atIndex:0]; [enc setBuffer:sb offset:eng->scr.lm_y1 atIndex:1];
                [enc setBuffer:bh.inv_perm.buf offset:bh.inv_perm.offset atIndex:2]; [enc setBuffer:iob offset:eng->io_logits_off atIndex:3];
                [enc setBytes:&cfg length:sizeof(cfg) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((bh.vocab_size + 255u) / 256u, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            {
                Q4Dims cfg{T, bh.vocab_size, 64u, 0u};
                [enc setComputePipelineState:eng->p_argmax_part];
                [enc setBuffer:iob offset:eng->io_logits_off atIndex:0]; [enc setBuffer:iob offset:eng->io_amx_pids_off atIndex:1];
                [enc setBuffer:iob offset:eng->io_amx_pvals_off atIndex:2]; [enc setBytes:&cfg length:sizeof(cfg) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(64, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [enc setComputePipelineState:eng->p_argmax_reduce];
                [enc setBuffer:iob offset:eng->io_amx_pids_off atIndex:0]; [enc setBuffer:iob offset:eng->io_amx_pvals_off atIndex:1];
                [enc setBuffer:iob offset:eng->io_amx_ids_off atIndex:2]; [enc setBuffer:iob offset:eng->io_amx_vals_off atIndex:3];
                [enc setBytes:&cfg length:sizeof(cfg) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
        });
        return 0;
    }
}

} // extern "C"
