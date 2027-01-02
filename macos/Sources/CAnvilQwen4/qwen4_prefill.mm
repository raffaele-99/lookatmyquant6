#import "qwen4_internal.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

static constexpr uint32_t kMaxPackedPrefillT = 512u;
static constexpr uint32_t kMaxSplitPrefillT  = 256u;
static constexpr size_t   kQsaScoresCapBytes = 8u * 1024u * 1024u;
static constexpr size_t   kQsaPeaksCapBytes  = 544u * 1024u;
static constexpr size_t   kSplitColdWaveMax  = 32u * 1024u * 1024u;
static constexpr size_t   kSplitMetaHalfSize = 128u * 1024u;
static constexpr size_t   kSplitMetaTotal    = 2u * kSplitMetaHalfSize;

// RAII guard for transient wrap_fresh buffers so zero residency entries leak.
struct Q4ScopedDynRefs {
    LamqMetalContext *ctx = nullptr;
    std::vector<id<MTLBuffer>> bufs;

    explicit Q4ScopedDynRefs(LamqMetalContext *c) : ctx(c) {}
    ~Q4ScopedDynRefs() { release(); }

    LamqBufRef wrap(LamqPtrView v) {
        if (!ctx || v.ptr == 0u || v.nbytes == 0u) return {nil, 0, 0};
        LamqBufRef r = ctx->wrap_fresh(v, true);
        if (r.buf) bufs.push_back(r.buf);
        return r;
    }

    void release() {
        if (!ctx || bufs.empty()) return;
        for (id<MTLBuffer> b : bufs) {
            ctx->remove_resident_dynamic(b);
        }
        bufs.clear();
    }
};

// Arena-aliased transient workspace layout for batched prefill (`T_cap <= 512` packed, `<= 256` split).
struct Q4PrefillLayout {
    uint32_t T_cap = 0;
    bool is_split = false;
    bool has_ple = false;

    // Persistent across layer phases
    size_t token_ids = 0, x_emb = 0, ple_emb = 0;
    size_t h_a = 0, h_b = 0, h_norm = 0;
    size_t h_in = 0, hc_dn = 0, hc_mix = 0, hc_inj = 0, hc_inj_raw = 0;
    size_t a_out = 0; // Also aliased by h_final after final layer!

    // Union Branch 1: PLE
    size_t ple_k = 0, ple_v = 0, ple_gv = 0, ple_gvn = 0;

    // Union Branch 2: HC fallback (non-NAX up projection)
    size_t hc_up = 0;

    // Union Branch 3: GDN
    size_t qkvz = 0, ab = 0, x_gdn = 0, y_gdn = 0, core = 0;
    size_t gdn_T_h = 0, gdn_AQK_h = 0, gdn_fac = 0, gdn_K_h = 0, gdn_Q_h = 0;

    // Union Branch 4: QSA
    size_t q_raw = 0, kv_idx = 0, q_rot = 0, gate = 0, iq_rot = 0;
    size_t attn_gated = 0, group_ids = 0, u_packed = 0, u_counts = 0;
    size_t qsa_scores = 0, qsa_peaks = 0;

    // Union Branch 5: MoE
    size_t sh_gu = 0, sh_mid = 0, sh_dn = 0, sh_gate = 0;
    size_t r_logits = 0, r_eids = 0, r_topw = 0;
    size_t xr_gu = 0, xr_dn = 0;
    size_t moe_slot_order = 0, moe_sorted_eids = 0;
    size_t moe_gu_units = 0, moe_dn_units = 0, moe_indirect = 0;
    size_t gu_out = 0, dn_out = 0;

    // Union Branch 6: MTP batched KV append
    size_t mtp_en = 0, mtp_hn = 0, mtp_pe = 0, mtp_ph = 0, mtp_kv_idx = 0;

    // Union Branch 7: DFlash-2 batched KV append
    size_t df2_x_a = 0, df2_x_b = 0, df2_kv = 0;

    size_t total_bytes = 0;

    void build(uint32_t tc, bool split, bool ple) {
        T_cap = tc;
        is_split = split;
        has_ple = ple;

        size_t off = 0;
        auto alloc = [&](size_t &cur_off, size_t bytes) -> size_t {
            size_t r = cur_off;
            cur_off = lamq_align_up(cur_off + std::max<size_t>(bytes, 256u), 256u);
            return r;
        };

        token_ids  = alloc(off, (size_t)tc * 4u);
        x_emb      = alloc(off, (size_t)tc * 2048u * 2u);
        ple_emb    = alloc(off, ple ? ((size_t)tc * 2048u * 2u) : 256u);
        h_a        = alloc(off, (size_t)tc * 8192u * 2u);
        h_b        = alloc(off, (size_t)tc * 8192u * 2u);
        h_norm     = alloc(off, (size_t)tc * 8192u * 2u);
        h_in       = alloc(off, (size_t)tc * 2048u * 2u);
        hc_dn      = alloc(off, (size_t)tc * 512u * 2u);
        hc_mix     = alloc(off, (size_t)tc * 512u * 2u);
        hc_inj     = alloc(off, (size_t)tc * 4u * 2u);
        hc_inj_raw = alloc(off, (size_t)tc * 4u * 2u);
        a_out      = alloc(off, (size_t)tc * 2048u * 2u);

        const size_t union_base = off;
        size_t peak = union_base;

        // Branch 1: PLE
        if (ple) {
            size_t u = union_base;
            ple_k   = alloc(u, (size_t)tc * 8192u * 2u);
            ple_v   = alloc(u, (size_t)tc * 2048u * 2u);
            ple_gv  = alloc(u, (size_t)tc * 8192u * 2u);
            ple_gvn = alloc(u, (size_t)tc * 8192u * 2u);
            peak = std::max(peak, u);
        }

        // Branch 2: HC fallback
        {
            size_t u = union_base;
            hc_up = alloc(u, (size_t)tc * 8192u * 2u);
            peak = std::max(peak, u);
        }

        // Branch 3: GDN
        {
            size_t u = union_base;
            const size_t nc = ((size_t)tc + 31u) >> 5u;
            qkvz      = alloc(u, (size_t)tc * 12288u * 2u);
            ab        = alloc(u, (size_t)tc * 64u * 2u);
            x_gdn     = alloc(u, (size_t)tc * 8192u * 4u);
            y_gdn     = alloc(u, (size_t)tc * 4096u * 4u);
            core      = alloc(u, (size_t)tc * 4096u * 2u);
            gdn_T_h   = alloc(u, 32u * nc * 32u * 32u * 2u);
            gdn_AQK_h = alloc(u, 32u * nc * 32u * 32u * 2u);
            gdn_fac   = alloc(u, 32u * nc * 32u * 4u * 4u);
            gdn_K_h   = alloc(u, 16u * nc * 32u * 128u * 2u);
            gdn_Q_h   = alloc(u, 16u * nc * 32u * 128u * 2u);
            peak = std::max(peak, u);
        }

        // Branch 4: QSA
        {
            size_t u = union_base;
            const size_t npairs = ((size_t)tc + 1u) >> 1u;
            q_raw      = alloc(u, (size_t)tc * 8192u * 2u);
            kv_idx     = alloc(u, (size_t)tc * 1664u * 2u);
            q_rot      = alloc(u, 16u * (size_t)tc * 256u * 2u);
            gate       = alloc(u, (size_t)tc * 4096u * 2u);
            iq_rot     = alloc(u, ((size_t)tc + 8u) * 4u * 128u * 2u);
            attn_gated = alloc(u, (size_t)tc * 4096u * 2u);
            group_ids  = alloc(u, (size_t)tc * 512u * 4u);
            u_packed   = alloc(u, npairs * 1024u * 4u);
            u_counts   = alloc(u, npairs * 4u);
            qsa_scores = alloc(u, kQsaScoresCapBytes);
            qsa_peaks  = alloc(u, kQsaPeaksCapBytes);
            peak = std::max(peak, u);
        }

        // Branch 5: MoE
        {
            size_t u = union_base;
            const size_t n_slots = (size_t)tc * 8u;
            sh_gu           = alloc(u, (size_t)tc * 1024u * 2u);
            sh_mid          = alloc(u, (size_t)tc * 512u * 2u);
            sh_dn           = alloc(u, (size_t)tc * 2048u * 2u);
            sh_gate         = alloc(u, (size_t)tc * 2u);
            r_logits        = alloc(u, (size_t)tc * 256u * 4u);
            r_eids          = alloc(u, n_slots * 4u);
            r_topw          = alloc(u, n_slots * 4u);
            xr_gu           = alloc(u, (size_t)tc * 2048u * 2u);
            xr_dn           = alloc(u, n_slots * 512u * 2u);
            moe_slot_order  = alloc(u, n_slots * 4u);
            moe_sorted_eids = alloc(u, n_slots * 4u);
            moe_gu_units    = alloc(u, 512u * 16u);
            moe_dn_units    = alloc(u, 512u * 16u);
            moe_indirect    = alloc(u, 2u * 16u);
            dn_out          = alloc(u, n_slots * 2048u * 4u);
            // Packed runs 1 wave so gu_out is dead before DN writes dn_out; Split runs multiple waves!
            gu_out          = split ? alloc(u, n_slots * 1024u * 4u) : dn_out;
            peak = std::max(peak, u);
        }

        // Branch 6: MTP batched KV append
        {
            size_t u = union_base;
            mtp_en     = alloc(u, (size_t)tc * 2048u * 2u);
            mtp_hn     = alloc(u, 4u * (size_t)tc * 2048u * 2u);
            mtp_pe     = alloc(u, (size_t)tc * 2048u * 2u);
            mtp_ph     = alloc(u, 4u * (size_t)tc * 2048u * 2u);
            mtp_kv_idx = alloc(u, (size_t)tc * 1664u * 2u);
            peak = std::max(peak, u);
        }

        // Branch 7: DFlash-2 batched KV append
        {
            size_t u = union_base;
            df2_x_a = alloc(u, (size_t)tc * 2048u * 2u);
            df2_x_b = alloc(u, (size_t)tc * 2048u * 2u);
            df2_kv  = alloc(u, (size_t)tc * 512u * 2u);
            peak = std::max(peak, u);
        }

        total_bytes = lamq_align_up(peak, 16384u);
    }
};

struct Q4SplitWaveMetaOffsets {
    static constexpr size_t kSlotOrder  = 0u;
    static constexpr size_t kSortedEids = 8192u;
    static constexpr size_t kGuUnits    = 16384u;
    static constexpr size_t kDnUnits    = 24576u;
    static constexpr size_t kGuCoff     = 32768u;
    static constexpr size_t kGuSoff     = 33792u;
    static constexpr size_t kDnCoff     = 34816u;
    static constexpr size_t kDnSoff     = 35840u;
    static constexpr size_t kSignOff    = 36864u;
};

struct Q4SplitWaveCounts {
    uint32_t n_sub = 0;
    uint32_t n_gu_units = 0;
    uint32_t n_dn_units = 0;
};

static Q4SplitWaveCounts build_split_wave_meta_cpu(
    const std::vector<uint32_t> &wave_eids_global,
    const std::vector<uint32_t> &wave_eids_local,
    const std::vector<uint32_t> &orig_slots_per_expert_off,
    const std::vector<uint32_t> &orig_slots_flat,
    const uint8_t *gu_fid_map,
    const uint8_t *dn_fid_map,
    uint8_t *half_base
) {
    Q4SplitWaveCounts res{};
    uint32_t *slot_order  = (uint32_t *)(half_base + Q4SplitWaveMetaOffsets::kSlotOrder);
    uint32_t *sorted_eids = (uint32_t *)(half_base + Q4SplitWaveMetaOffsets::kSortedEids);
    uint32_t *gu_units    = (uint32_t *)(half_base + Q4SplitWaveMetaOffsets::kGuUnits);
    uint32_t *dn_units    = (uint32_t *)(half_base + Q4SplitWaveMetaOffsets::kDnUnits);

    const uint32_t n_exp = (uint32_t)wave_eids_global.size();
    struct ExpSpan {
        uint32_t local_eid;
        uint32_t base;
        uint32_t cnt;
        uint8_t gf;
        uint8_t df;
    };
    ExpSpan spans[256];
    uint32_t pos = 0u;
    for (uint32_t i = 0u; i < n_exp; ++i) {
        const uint32_t ge = wave_eids_global[i];
        const uint32_t le = wave_eids_local[i];
        const uint32_t s0 = orig_slots_per_expert_off[ge];
        const uint32_t s1 = orig_slots_per_expert_off[ge + 1u];
        const uint32_t cnt = s1 - s0;
        spans[i] = {le, pos, cnt, gu_fid_map[ge], dn_fid_map[ge]};
        for (uint32_t k = s0; k < s1; ++k) {
            slot_order[pos] = orig_slots_flat[k];
            sorted_eids[pos] = le;
            pos++;
        }
    }
    res.n_sub = pos;
    if (pos == 0u) return res;

    // Emit GU units grouped by fid in {4, 5, 6}
    uint32_t nu_gu = 0u;
    for (uint8_t f = 4u; f <= 6u; ++f) {
        for (uint32_t i = 0u; i < n_exp; ++i) {
            if (spans[i].gf != f) continue;
            for (uint32_t off = 0u; off < spans[i].cnt; off += 32u) {
                const uint32_t c = std::min<uint32_t>(32u, spans[i].cnt - off);
                gu_units[nu_gu * 4u + 0u] = spans[i].local_eid;
                gu_units[nu_gu * 4u + 1u] = spans[i].base + off;
                gu_units[nu_gu * 4u + 2u] = c;
                gu_units[nu_gu * 4u + 3u] = (uint32_t)f;
                nu_gu++;
            }
        }
    }
    res.n_gu_units = nu_gu;

    // Emit DN units grouped by fid in {4, 5, 6}
    uint32_t nu_dn = 0u;
    for (uint8_t f = 4u; f <= 6u; ++f) {
        for (uint32_t i = 0u; i < n_exp; ++i) {
            if (spans[i].df != f) continue;
            for (uint32_t off = 0u; off < spans[i].cnt; off += 32u) {
                const uint32_t c = std::min<uint32_t>(32u, spans[i].cnt - off);
                dn_units[nu_dn * 4u + 0u] = spans[i].local_eid;
                dn_units[nu_dn * 4u + 1u] = spans[i].base + off;
                dn_units[nu_dn * 4u + 2u] = c;
                dn_units[nu_dn * 4u + 3u] = (uint32_t)f;
                nu_dn++;
            }
        }
    }
    res.n_dn_units = nu_dn;
    return res;
}

} // namespace

struct Q4Ane2xLayout {
    uint32_t M_cap = 0;
    bool has_ple = false;
    size_t wide_c1 = 0, wide_scratch = 0;
    size_t h_in_c0 = 0, h_in_c1 = 0, h_in_scratch = 0;
    size_t hc_inj_c0 = 0, hc_inj_c1 = 0, hc_inj_scratch = 0;
    size_t tok_c1 = 0, x_emb_c1 = 0, ple_emb_2x = 0;
    size_t bk_gdn_conv = 0, bk_gdn_rec = 0, bk_ple_conv = 0, bk_qsa_raw = 0;
    size_t total_bytes = 0;

    void build(uint32_t mc, bool ple, size_t qsa_raw_cap) {
        M_cap = mc;
        has_ple = ple;
        size_t off = 0;
        auto alloc = [&](size_t bytes) -> size_t {
            size_t r = off;
            off = lamq_align_up(off + std::max<size_t>(bytes, 256u), 256u);
            return r;
        };
        wide_c1        = alloc((size_t)mc * 8192u * 2u);
        wide_scratch   = alloc((size_t)mc * 8192u * 2u);
        h_in_c0        = alloc((size_t)mc * 2048u * 2u);
        h_in_c1        = alloc((size_t)mc * 2048u * 2u);
        h_in_scratch   = alloc((size_t)mc * 2048u * 2u);
        hc_inj_c0      = alloc((size_t)mc * 4u * 2u);
        hc_inj_c1      = alloc((size_t)mc * 4u * 2u);
        hc_inj_scratch = alloc((size_t)mc * 4u * 2u);
        tok_c1         = alloc((size_t)mc * 4u);
        x_emb_c1       = alloc((size_t)mc * 2048u * 2u);
        ple_emb_2x     = alloc(ple ? ((size_t)mc * 2u * 2048u * 2u) : 256u);
        bk_gdn_conv    = alloc(3u * 8192u * 2u);
        bk_gdn_rec     = alloc(32u * 128u * 128u * 4u);
        bk_ple_conv    = alloc(ple ? (9u * 8192u * 2u) : 256u);
        bk_qsa_raw     = alloc(std::max<size_t>(qsa_raw_cap, 4096u));
        total_bytes    = lamq_align_up(off, 16384u);
    }
};

struct Q4PrefillState {
    bool psos_ready = false;

    // Transient workspace (released immediately via q4_engine_prefill_release_workspace!)
    Q4PrefillLayout lay;
    id<MTLBuffer> ws_buf = nil;
    size_t ws_cap = 0;

    // Transient Causal 2-Chunk ANE state buffer (released on release_workspace!)
    Q4Ane2xLayout ane_lay;
    id<MTLBuffer> ane2x_buf = nil;
    size_t ane2x_cap = 0;

    // Split transient buffers (allocated lazily only for split checkpoints, released on release_workspace!)
    id<MTLBuffer> split_meta_buf = nil;
    id<MTLBuffer> cold_wave_buf = nil;
    size_t cold_wave_cap = 0;

    // Cached PSOs (prefill + reused decode kernels)
    id<MTLComputePipelineState> p_nax64_bf16 = nil, p_nax64_router_bf16 = nil;
    id<MTLComputePipelineState> p_nax64_q8 = nil, p_nax64_q6 = nil, p_nax64_q5 = nil, p_nax64_q4 = nil;
    id<MTLComputePipelineState> p_router_f32 = nil, p_sh_gate = nil;
    id<MTLComputePipelineState> p_hc_silu_inj = nil;
    id<MTLComputePipelineState> p_hc_upmix_nax_q6 = nil, p_hc_upmix_nax_q8 = nil;
    id<MTLComputePipelineState> p_hc_upmix_nax_q4 = nil, p_hc_upmix_nax_bf16 = nil;
    id<MTLComputePipelineState> p_ple_conv_add = nil, p_ple_conv_upd = nil;
    id<MTLComputePipelineState> p_gdn_pre = nil, p_gdn_conv_upd = nil;
    id<MTLComputePipelineState> p_gdn_s1 = nil, p_gdn_s2 = nil, p_gdn_scalar = nil;
    id<MTLComputePipelineState> p_qsa_score_nax = nil, p_qsa_union_bq2 = nil;
    id<MTLComputePipelineState> p_qsa_dense_sdpa[3] = {nil}, p_qsa_sparse_sdpa[3] = {nil};
    id<MTLComputePipelineState> p_moe_sort_plan = nil;
    id<MTLComputePipelineState> p_swiglu_rht512 = nil, p_swiglu_rht512_bits = nil;
    id<MTLComputePipelineState> p_moe_f456_gu = nil, p_moe_f456_dn = nil;
    id<MTLComputePipelineState> p_moe_per_gu = nil, p_moe_per_dn = nil;
    id<MTLComputePipelineState> p_ane_quant_x = nil, p_ane_unpack_tr = nil;

    // Reused PSOs from common / qwen4_kernels
    id<MTLComputePipelineState> p_bf16[8] = {nil}, p_fp16[8] = {nil}, p_bf12[8] = {nil};
    id<MTLComputePipelineState> p_q8[8] = {nil}, p_q6[8] = {nil}, p_q5[8] = {nil}, p_q4[8] = {nil};
    id<MTLComputePipelineState> p_embed_tile = nil, p_ple_gate = nil;
    id<MTLComputePipelineState> p_hc_group_norm = nil, p_hc_inj_only = nil, p_hc_mix = nil, p_hc_combine_norm = nil;
    id<MTLComputePipelineState> p_gdn_post = nil;
    id<MTLComputePipelineState> p_qsa_prep_q = nil, p_qsa_prep_iq = nil, p_qsa_update_ik = nil;
    id<MTLComputePipelineState> p_qsa_kv_store[3] = {nil};
    id<MTLComputePipelineState> p_qsa_top512 = nil, p_qsa_topk = nil;
    id<MTLComputePipelineState> p_rht2048 = nil, p_sh_swiglu = nil, p_router_top8 = nil;
    id<MTLComputePipelineState> p_moe_reduce_hc_shared = nil, p_copy_strided = nil;
    id<MTLComputePipelineState> p_mtp_pre_norm = nil, p_mtp_fc_add_norm = nil;

    bool cache_psos(LamqMetalContext *ctx) {
        if (psos_ready) return true;
        auto get = [&](const char *nm) -> id<MTLComputePipelineState> { return ctx->pso(nm); };

        p_nax64_bf16        = get("q4_prefill_nax_bf16_gemm");
        p_nax64_router_bf16 = get("q4_prefill_nax_router_bf16_f32");
        p_nax64_q8          = get("q4_prefill_nax_q8_g64_gemm");
        p_nax64_q6          = get("q4_prefill_nax_q6_g64_gemm");
        p_nax64_q5          = get("q4_prefill_nax_q5_g64_gemm");
        p_nax64_q4          = get("q4_prefill_nax_q4_g64_gemm");
        p_router_f32        = get("q4_prefill_router_f32");
        p_sh_gate           = get("q4_prefill_sh_gate_bf16");
        p_hc_silu_inj       = get("q4_prefill_hc_silu_inj_bf16");
        p_hc_upmix_nax_q6   = get("q4_prefill_hc_up_mix_nax_q6");
        p_hc_upmix_nax_q8   = get("q4_prefill_hc_up_mix_nax_q8");
        p_hc_upmix_nax_q4   = get("q4_prefill_hc_up_mix_nax_q4");
        p_hc_upmix_nax_bf16 = get("q4_prefill_hc_up_mix_nax_bf16");
        p_ple_conv_add      = get("q4_prefill_ple_conv_add_bf16");
        p_ple_conv_upd      = get("q4_prefill_ple_conv_update_bf16");
        p_gdn_pre           = get("q4_prefill_gdn_pre_bf16");
        p_gdn_conv_upd      = get("q4_prefill_gdn_conv_update_bf16");
        p_gdn_s1            = get("q4_prefill_gdn_chunk_s1_c32");
        p_gdn_s2            = get("q4_prefill_gdn_chunk_s2_c32");
        p_gdn_scalar        = get("q4_prefill_gdn_step_scalar_f32");
        p_qsa_score_nax     = get("q4_prefill_qsa_score_nax_peaks_f32");
        p_qsa_union_bq2     = get("q4_prefill_qsa_union_bq2_u32");
        p_qsa_dense_sdpa[0]  = get("q4_prefill_qsa_dense_sdpa_nax_bf16");
        p_qsa_dense_sdpa[1]  = get("q4_prefill_qsa_dense_sdpa_nax_q8");
        p_qsa_dense_sdpa[2]  = get("q4_prefill_qsa_dense_sdpa_nax_q4");
        p_qsa_sparse_sdpa[0] = get("q4_prefill_qsa_sparse_sdpa_nax_bf16");
        p_qsa_sparse_sdpa[1] = get("q4_prefill_qsa_sparse_sdpa_nax_q8");
        p_qsa_sparse_sdpa[2] = get("q4_prefill_qsa_sparse_sdpa_nax_q4");
        p_moe_sort_plan     = get("q4_prefill_moe_sort_plan_256");
        p_swiglu_rht512     = get("q4_prefill_swiglu_rht512_f16");
        p_swiglu_rht512_bits = get("q4_prefill_swiglu_rht512_bits_f16");
        p_moe_f456_gu       = get("q4_prefill_moe_f456_gu_nax");
        p_moe_f456_dn       = get("q4_prefill_moe_f456_dn_nax");
        p_moe_per_gu        = get("q4_prefill_moe_periodic_gu_nax");
        p_moe_per_dn        = get("q4_prefill_moe_periodic_dn_nax");
        p_ane_quant_x       = get("q4_ane_quant_x_bf16");
        p_ane_unpack_tr     = get("q4_ane_unpack_transpose_bf16");

        char buf[64];
        for (uint32_t t = 1u; t <= 8u; ++t) {
            std::snprintf(buf, sizeof(buf), "lamq_bf16_t%u_bf16", t);   p_bf16[t - 1u] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_fp16_t%u_bf16", t);   p_fp16[t - 1u] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_bf12_t%u_bf16", t);   p_bf12[t - 1u] = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_q8_g64_t%u_bf16", t); p_q8[t - 1u]   = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_q6_g64_t%u_bf16", t); p_q6[t - 1u]   = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_q5_g64_t%u_bf16", t); p_q5[t - 1u]   = get(buf);
            std::snprintf(buf, sizeof(buf), "lamq_q4_g64_t%u_bf16", t); p_q4[t - 1u]   = get(buf);
        }
        p_embed_tile        = get("q4_embed_tile_bf16");
        p_ple_gate          = get("q4_ple_gate_val_bf16");
        p_hc_group_norm     = get("q4_hc_group_norm_2048");
        p_hc_inj_only       = get("q4_hc_inj_only_bf16");
        p_hc_mix            = get("q4_hc_mix_bf16");
        p_hc_combine_norm   = get("q4_hc_combine_norm_2048");
        p_gdn_post          = get("q4_gdn_post_bf16");
        p_qsa_prep_q        = get("q4_qsa_prep_q_bf16");
        p_qsa_prep_iq       = get("q4_qsa_prep_iq_bf16");
        p_qsa_update_ik     = get("q4_qsa_update_ik_bf16");
        p_qsa_kv_store[0]   = get("q4_qsa_prep_kv_store_bf16");
        p_qsa_kv_store[1]   = get("q4_qsa_prep_kv_store_q8");
        p_qsa_kv_store[2]   = get("q4_qsa_prep_kv_store_q4");
        p_qsa_top512        = get("q4_qsa_top512_u32");
        p_qsa_topk          = get("q4_qsa_topk_groups_u32");
        p_rht2048           = get("lamq_rht2048_f16");
        p_sh_swiglu         = get("q4_shared_swiglu_bf16");
        p_router_top8       = get("q4_router_top8_256_u32");
        p_moe_reduce_hc_shared = get("q4_moe_reduce_hc_combine_norm_shared_bf16");
        p_copy_strided      = get("q4_copy_strided_bf16");
        p_mtp_pre_norm      = get("q4_mtp_pre_norm_bf16");
        p_mtp_fc_add_norm   = get("q4_mtp_fc_add_norm_2048");

        psos_ready = p_nax64_bf16 && p_nax64_router_bf16 &&
                     p_nax64_q8 && p_nax64_q6 && p_nax64_q5 && p_nax64_q4 &&
                     p_router_f32 && p_sh_gate && p_hc_silu_inj &&
                     p_hc_upmix_nax_q6 && p_hc_upmix_nax_q8 && p_hc_upmix_nax_q4 && p_hc_upmix_nax_bf16 &&
                     p_ple_conv_add && p_ple_conv_upd && p_gdn_pre && p_gdn_conv_upd &&
                     p_gdn_s1 && p_gdn_s2 && p_qsa_score_nax && p_qsa_union_bq2 &&
                     p_qsa_dense_sdpa[0] && p_qsa_dense_sdpa[1] && p_qsa_dense_sdpa[2] &&
                     p_qsa_sparse_sdpa[0] && p_qsa_sparse_sdpa[1] && p_qsa_sparse_sdpa[2] &&
                     p_moe_sort_plan && p_swiglu_rht512 && p_swiglu_rht512_bits &&
                     p_moe_f456_gu && p_moe_f456_dn && p_moe_per_gu && p_moe_per_dn &&
                     p_embed_tile && p_ple_gate && p_hc_group_norm && p_hc_combine_norm &&
                     p_gdn_post && p_qsa_prep_q && p_qsa_prep_iq && p_qsa_update_ik &&
                     p_qsa_kv_store[0] && p_qsa_kv_store[1] && p_qsa_kv_store[2] &&
                     p_qsa_top512 && p_qsa_topk && p_rht2048 && p_sh_swiglu &&
                     p_router_top8 && p_moe_reduce_hc_shared && p_copy_strided &&
                     p_mtp_pre_norm && p_mtp_fc_add_norm &&
                     p_ane_quant_x && p_ane_unpack_tr;
        return psos_ready;
    }

    id<MTLBuffer> ensure_workspace(LamqMetalContext *ctx, uint32_t T, bool is_split, bool has_ple) {
        const uint32_t cap_max = is_split ? kMaxSplitPrefillT : kMaxPackedPrefillT;
        const uint32_t target_tc = std::min<uint32_t>(cap_max, std::max<uint32_t>(64u, (T + 63u) & ~63u));
        if (ws_buf != nil && lay.T_cap >= target_tc && lay.is_split == is_split && (!has_ple || lay.has_ple)) {
            ctx->ensure_resident_dynamic(ws_buf);
            return ws_buf;
        }
        const uint32_t new_tc = std::max<uint32_t>(target_tc, (lay.is_split == is_split) ? lay.T_cap : 0u);
        lay.build(new_tc, is_split, has_ple || lay.has_ple);
        if (ws_buf != nil && ws_cap >= lay.total_bytes) {
            ctx->ensure_resident_dynamic(ws_buf);
            return ws_buf;
        }
        if (ws_buf != nil) {
            ctx->remove_resident_dynamic(ws_buf);
            ws_buf = nil;
            ws_cap = 0;
        }
        ws_buf = [ctx->device newBufferWithLength:lay.total_bytes options:MTLResourceStorageModeShared];
        if (!ws_buf) return nil;
        ws_cap = lay.total_bytes;
        ctx->ensure_resident_dynamic(ws_buf);
        return ws_buf;
    }

    id<MTLBuffer> ensure_split_meta(LamqMetalContext *ctx) {
        if (split_meta_buf != nil) {
            ctx->ensure_resident_dynamic(split_meta_buf);
            return split_meta_buf;
        }
        split_meta_buf = [ctx->device newBufferWithLength:kSplitMetaTotal options:MTLResourceStorageModeShared];
        if (split_meta_buf != nil) ctx->ensure_resident_dynamic(split_meta_buf);
        return split_meta_buf;
    }

    id<MTLBuffer> ensure_cold_wave(LamqMetalContext *ctx, size_t needed_bytes) {
        const size_t aligned = lamq_align_up(std::max<size_t>(needed_bytes + 64u, 65536u), 16384u);
        if (cold_wave_buf != nil && cold_wave_cap >= aligned) {
            ctx->ensure_resident_dynamic(cold_wave_buf);
            return cold_wave_buf;
        }
        if (cold_wave_buf != nil) {
            ctx->remove_resident_dynamic(cold_wave_buf);
            cold_wave_buf = nil;
            cold_wave_cap = 0;
        }
        cold_wave_buf = [ctx->device newBufferWithLength:aligned options:MTLResourceStorageModeShared];
        if (!cold_wave_buf) return nil;
        cold_wave_cap = aligned;
        ctx->ensure_resident_dynamic(cold_wave_buf);
        return cold_wave_buf;
    }

    id<MTLBuffer> ensure_ane2x(LamqMetalContext *ctx, uint32_t M, bool has_ple, size_t qsa_raw_cap) {
        if (ane2x_buf != nil && ane_lay.M_cap >= M && (!has_ple || ane_lay.has_ple) &&
            (ane_lay.total_bytes - ane_lay.bk_qsa_raw) >= qsa_raw_cap) {
            ctx->ensure_resident_dynamic(ane2x_buf);
            return ane2x_buf;
        }
        const uint32_t new_mc = std::max<uint32_t>(M, ane_lay.M_cap);
        ane_lay.build(new_mc, has_ple || ane_lay.has_ple, qsa_raw_cap);
        if (ane2x_buf != nil && ane2x_cap >= ane_lay.total_bytes) {
            ctx->ensure_resident_dynamic(ane2x_buf);
            return ane2x_buf;
        }
        if (ane2x_buf != nil) {
            ctx->remove_resident_dynamic(ane2x_buf);
            ane2x_buf = nil;
            ane2x_cap = 0;
        }
        ane2x_buf = [ctx->device newBufferWithLength:ane_lay.total_bytes options:MTLResourceStorageModeShared];
        if (!ane2x_buf) return nil;
        ane2x_cap = ane_lay.total_bytes;
        ctx->ensure_resident_dynamic(ane2x_buf);
        return ane2x_buf;
    }

    void release_workspace(LamqMetalContext *ctx) {
        if (ctx) {
            if (ws_buf != nil) ctx->remove_resident_dynamic(ws_buf);
            if (ane2x_buf != nil) ctx->remove_resident_dynamic(ane2x_buf);
            if (split_meta_buf != nil) ctx->remove_resident_dynamic(split_meta_buf);
            if (cold_wave_buf != nil) ctx->remove_resident_dynamic(cold_wave_buf);
        }
        ws_buf = nil;
        ws_cap = 0;
        ane2x_buf = nil;
        ane2x_cap = 0;
        ane_lay = Q4Ane2xLayout{};
        split_meta_buf = nil;
        cold_wave_buf = nil;
        cold_wave_cap = 0;
        lay = Q4PrefillLayout{};
    }

    void encode_linear(
        LamqMtl4Pass &pass,
        const Q4BoundLinear &lin,
        uint32_t T,
        id<MTLBuffer> x_buf, NSUInteger x_off,
        id<MTLBuffer> y_buf, NSUInteger y_off
    ) const {
        if ((lin.K & 63u) == 0u && lin.K >= 64u) {
            Q4Dims d{T, lin.M, lin.K, lin.aux};
            const MTLSize grid = MTLSizeMake((lin.M + 63u) / 64u, (T + 63u) / 64u, 1);
            const MTLSize tg = MTLSizeMake(128, 1, 1);
            if (lin.kind == Q4_LIN_BF16) {
                pass.set_pso(p_nax64_bf16);
                pass.set_buf(0, x_buf, x_off);
                pass.set_buf(1, lin.w0);
                pass.set_buf(2, y_buf, y_off);
                pass.set_bytes(3, &d, sizeof(d));
                pass.dispatch_tgs(grid, tg);
                return;
            }
            if (lin.kind == Q4_LIN_Q8 || lin.kind == Q4_LIN_Q6 || lin.kind == Q4_LIN_Q5 || lin.kind == Q4_LIN_Q4) {
                id<MTLComputePipelineState> st = (lin.kind == Q4_LIN_Q8) ? p_nax64_q8
                                               : (lin.kind == Q4_LIN_Q6) ? p_nax64_q6
                                               : (lin.kind == Q4_LIN_Q5) ? p_nax64_q5 : p_nax64_q4;
                pass.set_pso(st);
                pass.set_buf(0, x_buf, x_off);
                pass.set_buf(1, lin.w0);
                pass.set_buf(2, lin.w1);
                pass.set_buf(3, lin.w2);
                pass.set_buf(4, y_buf, y_off);
                pass.set_bytes(5, &d, sizeof(d));
                pass.dispatch_tgs(grid, tg);
                return;
            }
        }
        // Fallback for FP16 / BF12 / non-multiple-of-64 K
        const NSUInteger ntg = (lin.M + 7u) / 8u;
        for (uint32_t t0 = 0u; t0 < T; t0 += 8u) {
            const uint32_t tc = std::min<uint32_t>(8u, T - t0);
            const uint32_t ti = tc - 1u;
            const NSUInteger xo = x_off + (NSUInteger)t0 * lin.K * 2u;
            const NSUInteger yo = y_off + (NSUInteger)t0 * lin.M * 2u;
            Q4Dims dc{tc, lin.M, lin.K, lin.aux};
            if (lin.kind == Q4_LIN_BF16 || lin.kind == Q4_LIN_FP16) {
                pass.set_pso((lin.kind == Q4_LIN_BF16) ? p_bf16[ti] : p_fp16[ti]);
                pass.set_buf(0, x_buf, xo);
                pass.set_buf(1, lin.w0);
                pass.set_buf(2, y_buf, yo);
                pass.set_bytes(3, &dc, sizeof(dc));
                pass.dispatch_tgs(MTLSizeMake(ntg, 1, 1), MTLSizeMake(128, 1, 1));
            } else if (lin.kind == Q4_LIN_BF12) {
                pass.set_pso(p_bf12[ti]);
                pass.set_buf(0, x_buf, xo);
                pass.set_buf(1, lin.w0);
                pass.set_buf(2, lin.w1);
                pass.set_buf(3, lin.w2);
                pass.set_buf(4, lin.w3);
                pass.set_buf(5, y_buf, yo);
                pass.set_bytes(6, &dc, sizeof(dc));
                pass.dispatch_tgs(MTLSizeMake(ntg, 1, 1), MTLSizeMake(128, 1, 1));
            } else {
                id<MTLComputePipelineState> st = (lin.kind == Q4_LIN_Q8) ? p_q8[ti]
                                               : (lin.kind == Q4_LIN_Q6) ? p_q6[ti]
                                               : (lin.kind == Q4_LIN_Q5) ? p_q5[ti] : p_q4[ti];
                pass.set_pso(st);
                pass.set_buf(0, x_buf, xo);
                pass.set_buf(1, lin.w0);
                pass.set_buf(2, lin.w1);
                pass.set_buf(3, lin.w2);
                pass.set_buf(4, y_buf, yo);
                pass.set_bytes(5, &dc, sizeof(dc));
                pass.dispatch_tgs(MTLSizeMake(ntg, 1, 1), MTLSizeMake(128, 1, 1));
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
        if (M == 1u && K == 2048u) {
            Q4Dims d{T, 0u, 0u, 0u};
            pass.set_pso(p_sh_gate);
            pass.set_buf(0, x_buf, x_off);
            pass.set_buf(1, w_buf);
            pass.set_buf(2, y_buf, y_off);
            pass.set_bytes(3, &d, sizeof(d));
            pass.dispatch_tgs(MTLSizeMake((T + 3u) / 4u, 1, 1), MTLSizeMake(128, 1, 1));
            return;
        }
        if ((K & 63u) == 0u && K >= 64u && M >= 32u) {
            Q4Dims d{T, M, K, 0u};
            pass.set_pso(p_nax64_bf16);
            pass.set_buf(0, x_buf, x_off);
            pass.set_buf(1, w_buf);
            pass.set_buf(2, y_buf, y_off);
            pass.set_bytes(3, &d, sizeof(d));
            pass.dispatch_tgs(MTLSizeMake((M + 63u) / 64u, (T + 63u) / 64u, 1), MTLSizeMake(128, 1, 1));
            return;
        }
        const NSUInteger ntg = (M + 7u) / 8u;
        for (uint32_t t0 = 0u; t0 < T; t0 += 8u) {
            const uint32_t tc = std::min<uint32_t>(8u, T - t0);
            Q4Dims d{tc, M, K, 0u};
            pass.set_pso(p_bf16[tc - 1u]);
            pass.set_buf(0, x_buf, x_off + (NSUInteger)t0 * K * 2u);
            pass.set_buf(1, w_buf);
            pass.set_buf(2, y_buf, y_off + (NSUInteger)t0 * M * 2u);
            pass.set_bytes(3, &d, sizeof(d));
            pass.dispatch_tgs(MTLSizeMake(ntg, 1, 1), MTLSizeMake(128, 1, 1));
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
        if (is_bf16) {
            Q4Dims d{T, 256u, 2048u, 0u};
            pass.set_pso(p_nax64_router_bf16);
            pass.set_buf(0, x_buf, x_off);
            pass.set_buf(1, router_w);
            pass.set_buf(2, y_buf, y_off);
            pass.set_bytes(3, &d, sizeof(d));
            pass.dispatch_tgs(MTLSizeMake(4, (T + 63u) / 64u, 1), MTLSizeMake(128, 1, 1));
        } else {
            Q4Dims d{T, 0u, 0u, 0u};
            pass.set_pso(p_router_f32);
            pass.set_buf(0, x_buf, x_off);
            pass.set_buf(1, router_w);
            pass.set_buf(2, y_buf, y_off);
            pass.set_bytes(3, &d, sizeof(d));
            pass.dispatch_tgs(MTLSizeMake(64, (T + 7u) / 8u, 1), MTLSizeMake(128, 1, 1));
        }
    }

    void encode_hc_to(
        LamqMtl4Pass &pass,
        const Q4BoundHC &hc,
        uint32_t T,
        id<MTLBuffer> ws,
        NSUInteger h_norm_off,
        LamqBufRef out_mixed,
        LamqBufRef out_inj
    ) const {
        encode_linear(pass, hc.dn, T, ws, h_norm_off, ws, lay.hc_dn);
        if (hc.use_combine && hc.separate_inject) {
            encode_bf16_raw(pass, hc.block_inject, T, 4u, 8192u, ws, h_norm_off, ws, lay.hc_inj_raw);
        }
        pass.barrier();

        const bool fused_comb = (hc.use_combine != 0u && !hc.separate_inject);
        const bool bf16_act = (hc.up.kind == Q4_LIN_Q6 || hc.up.kind == Q4_LIN_Q4) && !hc.separate_inject;
        {
            const uint32_t flags = (fused_comb ? 1u : 0u) | (bf16_act ? 2u : 0u);
            Q4Dims d{T, hc.down_m, hc.dn.M, flags};
            pass.set_pso(p_hc_silu_inj);
            pass.set_buf(0, ws, lay.hc_dn);
            pass.set_buf(1, ws, lay.hc_mix);
            pass.set_buf(2, out_inj);
            pass.set_bytes(3, &d, sizeof(d));
            pass.dispatch_tgs(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
        }
        if (hc.use_combine && hc.separate_inject) {
            Q4Dims d{T * 4u, 0u, 0u, 0u};
            pass.set_pso(p_hc_inj_only);
            pass.set_buf(0, ws, lay.hc_inj_raw);
            pass.set_buf(1, out_inj);
            pass.set_bytes(2, &d, sizeof(d));
            pass.dispatch_tgs(MTLSizeMake((T * 4u + 63u) / 64u, 1, 1), MTLSizeMake(64, 1, 1));
        }
        pass.barrier();

        if (hc.down_m == 256u && hc.up.M == 8192u && hc.up.K == 256u &&
            (hc.up.kind == Q4_LIN_Q6 || hc.up.kind == Q4_LIN_Q8 ||
             hc.up.kind == Q4_LIN_Q4 || hc.up.kind == Q4_LIN_BF16)) {
            id<MTLComputePipelineState> st = (hc.up.kind == Q4_LIN_Q6) ? p_hc_upmix_nax_q6
                                           : (hc.up.kind == Q4_LIN_Q8) ? p_hc_upmix_nax_q8
                                           : (hc.up.kind == Q4_LIN_Q4) ? p_hc_upmix_nax_q4 : p_hc_upmix_nax_bf16;
            Q4Dims d{T, 0u, 0u, 0u};
            pass.set_pso(st);
            pass.set_buf(0, ws, lay.hc_mix);
            pass.set_buf(1, hc.up.w0);
            pass.set_buf(2, hc.up.w1.buf ? hc.up.w1 : LamqBufRef{ws, 0, 0});
            pass.set_buf(3, hc.up.w2.buf ? hc.up.w2 : LamqBufRef{ws, 0, 0});
            pass.set_buf(4, ws, h_norm_off);
            pass.set_buf(5, out_mixed);
            pass.set_bytes(6, &d, sizeof(d));
            pass.dispatch_tgs(MTLSizeMake(32, (T + 63u) / 64u, 1), MTLSizeMake(128, 1, 1));
            return;
        }

        encode_linear(pass, hc.up, T, ws, lay.hc_mix, ws, lay.hc_up);
        pass.barrier();
        {
            Q4Dims d{T, 0u, 0u, 0u};
            pass.set_pso(p_hc_mix);
            pass.set_buf(0, ws, lay.hc_up);
            pass.set_buf(1, ws, h_norm_off);
            pass.set_buf(2, out_mixed);
            pass.set_bytes(3, &d, sizeof(d));
            pass.dispatch_tgs(MTLSizeMake(T * 8u, 1, 1), MTLSizeMake(256, 1, 1));
        }
    }

    void encode_hc(
        LamqMtl4Pass &pass,
        const Q4BoundHC &hc,
        uint32_t T,
        id<MTLBuffer> ws,
        NSUInteger h_norm_off,
        NSUInteger out_mixed_off,
        NSUInteger out_inj_off
    ) const {
        encode_hc_to(
            pass, hc, T, ws, h_norm_off,
            LamqBufRef{ws, out_mixed_off, (NSUInteger)T * 2048u * 2u},
            LamqBufRef{ws, out_inj_off, (NSUInteger)T * 4u * 2u}
        );
    }

    // Rank 7 ANE extensibility: cleanly isolated GDN attention input projections (qkvz + ab).
    int encode_gdn_attn_proj(
        LamqMtl4Pass &pass,
        const Q4BoundLayer &bl,
        uint32_t T,
        uint32_t start_pos,
        id<MTLBuffer> ws,
        const Q4PrefillAneAttnHook *ane_hook
    ) const {
        if (ane_hook && ane_hook->fn) {
            if (pass.commit_async() != 0) return -20;
            uint64_t signal_out = 0;
            Q4PrefillAneAttnArgs a{};
            a.layer_idx = (uint32_t)bl.layer_idx;
            a.is_full_attn = 0u;
            a.T = T;
            a.start_pos = start_pos;
            a.h_in_mtl_buf = (__bridge void *)ws;
            a.h_in_off = lay.h_in;
            a.dst_a_mtl_buf = (__bridge void *)ws;
            a.dst_a_off = lay.qkvz;
            a.dst_b_mtl_buf = (__bridge void *)ws;
            a.dst_b_off = lay.ab;
            a.sync_event = (__bridge void *)pass.ctx->sync_event;
            a.wait_value = pass.async_sig;
            a.signal_value_out = &signal_out;
            const int hrc = ane_hook->fn(ane_hook->user, &a);
            if (hrc < 0) return hrc;
            if (!pass.begin_chained(pass.ctx, (hrc == 0 && signal_out > 0) ? signal_out : pass.async_sig, true)) {
                return -12;
            }
            if (hrc == 0) return 0;
        }
        encode_bf16_raw(pass, bl.gdn_in_proj_ab, T, 64u, 2048u, ws, lay.h_in, ws, lay.ab);
        encode_linear(pass, bl.gdn_qkvz, T, ws, lay.h_in, ws, lay.qkvz);
        return 0;
    }

    // Rank 7 ANE extensibility: cleanly isolated QSA attention input projections (q_proj + kv_idx).
    int encode_qsa_attn_proj(
        LamqMtl4Pass &pass,
        const Q4BoundLayer &bl,
        uint32_t T,
        uint32_t start_pos,
        id<MTLBuffer> ws,
        const Q4PrefillAneAttnHook *ane_hook
    ) const {
        if (ane_hook && ane_hook->fn) {
            if (pass.commit_async() != 0) return -20;
            uint64_t signal_out = 0;
            Q4PrefillAneAttnArgs a{};
            a.layer_idx = (uint32_t)bl.layer_idx;
            a.is_full_attn = 1u;
            a.T = T;
            a.start_pos = start_pos;
            a.h_in_mtl_buf = (__bridge void *)ws;
            a.h_in_off = lay.h_in;
            a.dst_a_mtl_buf = (__bridge void *)ws;
            a.dst_a_off = lay.q_raw;
            a.dst_b_mtl_buf = (__bridge void *)ws;
            a.dst_b_off = lay.kv_idx;
            a.sync_event = (__bridge void *)pass.ctx->sync_event;
            a.wait_value = pass.async_sig;
            a.signal_value_out = &signal_out;
            const int hrc = ane_hook->fn(ane_hook->user, &a);
            if (hrc < 0) return hrc;
            if (!pass.begin_chained(pass.ctx, (hrc == 0 && signal_out > 0) ? signal_out : pass.async_sig, true)) {
                return -12;
            }
            if (hrc == 0) return 0;
        }
        if (bl.qsa_kv_idx_lin.kind != Q4_LIN_NONE) {
            encode_linear(pass, bl.qsa_kv_idx_lin, T, ws, lay.h_in, ws, lay.kv_idx);
        } else {
            encode_bf16_raw(pass, bl.qsa_kv_idx_w, T, 1664u, 2048u, ws, lay.h_in, ws, lay.kv_idx);
        }
        encode_linear(pass, bl.qsa_q_proj, T, ws, lay.h_in, ws, lay.q_raw);
        return 0;
    }

    void encode_split_wave(
        LamqMtl4Pass &pass,
        id<MTLBuffer> ws,
        id<MTLBuffer> meta_buf,
        size_t meta_off,
        const Q4SplitWaveCounts &cnt,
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
        if (cnt.n_sub == 0u) return;
        const LamqBufRef dummy{ws, 0, 0};

        // 1. Grouped NAX Gate/Up -> gu_out[0..n_sub-1, 1024] (sorted!)
        pass.set_pso(p_moe_f456_gu);
        pass.set_buf(0, ws, lay.xr_gu);
        pass.set_buf(1, gu_codes);
        pass.set_buf(2, gu_scales);
        pass.set_buf(3, gu_coff);
        pass.set_buf(4, gu_soff);
        pass.set_buf(5, gu_luts[4].buf ? gu_luts[4] : dummy);
        pass.set_buf(6, gu_luts[5].buf ? gu_luts[5] : dummy);
        pass.set_buf(7, gu_luts[6].buf ? gu_luts[6] : dummy);
        pass.set_buf(8, meta_buf, meta_off + Q4SplitWaveMetaOffsets::kGuUnits);
        pass.set_buf(9, meta_buf, meta_off + Q4SplitWaveMetaOffsets::kSlotOrder);
        pass.set_buf(10, ws, lay.gu_out);
        pass.dispatch_tgs(MTLSizeMake(cnt.n_gu_units, 16, 1), MTLSizeMake(128, 1, 1));
        pass.barrier();

        // 2. Sorted 1-bit sign SwiGLU + RHT-512 -> xr_dn[0..n_sub-1, 512] (sorted!)
        pass.set_pso(p_swiglu_rht512_bits);
        pass.set_buf(0, ws, lay.gu_out);
        pass.set_buf(1, sign_bits);
        pass.set_buf(2, sign_offs);
        pass.set_buf(3, meta_buf, meta_off + Q4SplitWaveMetaOffsets::kSortedEids);
        pass.set_buf(4, ws, lay.xr_dn);
        pass.dispatch_tgs(MTLSizeMake(cnt.n_sub, 1, 1), MTLSizeMake(256, 1, 1));
        pass.barrier();

        // 3. Grouped NAX Down -> dn_out[orig_slot, 2048] (original router slot order!)
        pass.set_pso(p_moe_f456_dn);
        pass.set_buf(0, ws, lay.xr_dn);
        pass.set_buf(1, dn_codes);
        pass.set_buf(2, dn_scales);
        pass.set_buf(3, dn_coff);
        pass.set_buf(4, dn_soff);
        pass.set_buf(5, dn_luts[4].buf ? dn_luts[4] : dummy);
        pass.set_buf(6, dn_luts[5].buf ? dn_luts[5] : dummy);
        pass.set_buf(7, dn_luts[6].buf ? dn_luts[6] : dummy);
        pass.set_buf(8, meta_buf, meta_off + Q4SplitWaveMetaOffsets::kDnUnits);
        pass.set_buf(9, meta_buf, meta_off + Q4SplitWaveMetaOffsets::kSlotOrder);
        pass.set_buf(10, ws, lay.dn_out);
        pass.dispatch_tgs(MTLSizeMake(cnt.n_dn_units, 32, 1), MTLSizeMake(128, 1, 1));
    }
};

void q4_prefill_destroy(Q4PrefillState *state, LamqMetalContext *ctx) {
    if (!state) return;
    state->release_workspace(ctx);
    delete state;
}

extern "C" {

void q4_engine_prefill_release_workspace(Q4NativeEngine *eng) {
    if (!eng) return;
    @autoreleasepool {
        Q4PrefillAccess acc;
        if (!q4_internal_get_prefill_access(eng, acc)) return;
        if (*acc.prefill_slot) {
            (*acc.prefill_slot)->release_workspace(acc.ctx);
        }
    }
}

uint64_t q4_engine_prefill_workspace_bytes(const Q4NativeEngine *eng) {
    const Q4PrefillState *st = q4_internal_get_prefill_state(eng);
    if (!st) return 0u;
    return (uint64_t)(st->ws_cap + st->ane2x_cap + (st->split_meta_buf ? kSplitMetaTotal : 0u) + st->cold_wave_cap);
}

int q4_engine_prefill_chunk(Q4NativeEngine *eng, const Q4CacheDesc *cache, Q4PrefillArgs *args) {
    if (!eng || !cache || !args) return -1;
    Q4PrefillAccess acc;
    if (!q4_internal_get_prefill_access(eng, acc)) return -1;
    if (!acc.ctx->supports_metal4) return -10;

    const uint32_t T = args->T;
    const uint32_t max_T = acc.is_split ? kMaxSplitPrefillT : kMaxPackedPrefillT;
    if (T == 0u || T > max_T) return -2;
    const int kv_idx_mode = (cache->kv_bits == 0u) ? 0 : (cache->kv_bits == 8u ? 1 : (cache->kv_bits == 4u ? 2 : -1));
    if (kv_idx_mode < 0) return -3;
    if (args->start_pos + T > cache->cap) return -2;
    if (args->use_x_emb == 0u && (!acc.has_gpu_embed || !args->token_ids)) return -2;
    if (args->use_x_emb != 0u && !args->x_emb_cpu && args->x_emb.ptr == 0u) return -2;

    @autoreleasepool {
        if (!*acc.prefill_slot) {
            *acc.prefill_slot = new Q4PrefillState();
        }
        Q4PrefillState *ps = *acc.prefill_slot;
        if (!ps->cache_psos(acc.ctx)) return -11;

        id<MTLBuffer> ws = ps->ensure_workspace(acc.ctx, T, acc.is_split != 0, acc.n_ple > 0u);
        if (!ws) return -4;
        uint8_t *ws_base = (uint8_t *)[ws contents];
        const auto &L = ps->lay;
        if (acc.delta_count) *acc.delta_count = 0u;

        // Wrap cache planes (persistent O(1) dynamic cache lookup)
        auto b_cos = acc.ctx->wrap(cache->cos_table, true);
        auto b_sin = acc.ctx->wrap(cache->sin_table, true);
        if (!b_cos.buf || !b_sin.buf) return -6;

        std::vector<LamqBufRef> c_gdn_conv(acc.n_layers), c_gdn_rec(acc.n_layers), c_ple_conv(acc.n_layers);
        std::vector<LamqBufRef> c_kc(acc.n_layers), c_ks(acc.n_layers), c_kb(acc.n_layers);
        std::vector<LamqBufRef> c_vc(acc.n_layers), c_vs(acc.n_layers), c_vb(acc.n_layers);
        std::vector<LamqBufRef> c_qraw(acc.n_layers), c_qcmp(acc.n_layers);
        for (uint32_t li = 0u; li < acc.n_layers; ++li) {
            const auto &bl = acc.layers[li];
            if (bl.has_ple) {
                c_ple_conv[li] = acc.ctx->wrap(cache->ple_conv[li], true);
                if (!c_ple_conv[li].buf) return -7;
            }
            if (!bl.is_full_attn) {
                c_gdn_conv[li] = acc.ctx->wrap(cache->gdn_conv[li], true);
                c_gdn_rec[li]  = acc.ctx->wrap(cache->gdn_rec[li], true);
                if (!c_gdn_conv[li].buf || !c_gdn_rec[li].buf) return -8;
            } else {
                c_kc[li]   = acc.ctx->wrap(cache->k_cache[li], true);
                c_vc[li]   = acc.ctx->wrap(cache->v_cache[li], true);
                c_qraw[li] = acc.ctx->wrap(cache->qsa_k_raw[li], true);
                c_qcmp[li] = acc.ctx->wrap(cache->qsa_k_cmp[li], true);
                if (!c_kc[li].buf || !c_vc[li].buf || !c_qraw[li].buf || !c_qcmp[li].buf) return -10;
                if (cache->kv_bits != 0u) {
                    c_ks[li] = acc.ctx->wrap(cache->k_scale[li], true);
                    c_kb[li] = acc.ctx->wrap(cache->k_bias[li], true);
                    c_vs[li] = acc.ctx->wrap(cache->v_scale[li], true);
                    c_vb[li] = acc.ctx->wrap(cache->v_bias[li], true);
                    if (!c_ks[li].buf || !c_kb[li].buf || !c_vs[li].buf || !c_vb[li].buf) return -11;
                } else {
                    c_ks[li] = c_kb[li] = c_vs[li] = c_vb[li] = {ws, 0, 0};
                }
            }
        }

        // Transient caller-owned I/O wrappers (automatically removed from residency on return!)
        Q4ScopedDynRefs dyn_refs(acc.ctx);

        LamqBufRef b_xemb{ws, (NSUInteger)L.x_emb, (NSUInteger)((size_t)T * 2048u * 2u)};
        if (args->use_x_emb == 0u) {
            std::memcpy(ws_base + L.token_ids, args->token_ids, (size_t)T * sizeof(int32_t));
        } else if (args->x_emb_cpu != nullptr) {
            std::memcpy(ws_base + L.x_emb, args->x_emb_cpu, (size_t)T * 2048u * 2u);
        } else {
            b_xemb = dyn_refs.wrap(args->x_emb);
            if (!b_xemb.buf) return -6;
        }

        const bool l0_has_ple = (acc.layers[0].has_ple != 0);
        const bool async_ple_2cb = (!acc.is_split && acc.n_ple > 0u && !l0_has_ple && args->ple_fill_cb != nullptr);
        const bool async_ple_split = (acc.is_split && acc.n_ple > 0u && !l0_has_ple && args->ple_fill_cb != nullptr);
        LamqBufRef b_ple{ws, (NSUInteger)L.ple_emb, (NSUInteger)((size_t)T * 2048u * 2u)};
        if (acc.n_ple > 0u) {
            if (async_ple_2cb || async_ple_split) {
                // Filled asynchronously into ws_base + L.ple_emb after Layer 0 starts!
            } else if (args->ple_fill_cb != nullptr) {
                if (args->ple_fill_cb(args->ple_fill_user, ws_base + L.ple_emb) != 0) return -26;
            } else if (args->ple_emb_cpu != nullptr) {
                std::memcpy(ws_base + L.ple_emb, args->ple_emb_cpu, (size_t)T * 2048u * 2u);
            } else if (args->ple_emb.ptr != 0u) {
                b_ple = dyn_refs.wrap(args->ple_emb);
                if (!b_ple.buf) return -6;
            } else {
                return -2;
            }
        }

        LamqBufRef b_logits{nil, 0, 0};
        if (args->compute_last_logits != 0u) {
            if (args->logits_out.ptr != 0u) {
                b_logits = dyn_refs.wrap(args->logits_out);
                if (!b_logits.buf) return -6;
            } else {
                b_logits = {acc.io_buf, (NSUInteger)acc.io_logits_off, (NSUInteger)((size_t)acc.vocab_size * 4u)};
            }
        }
        LamqBufRef b_wide = dyn_refs.wrap(args->wide_h_out);
        LamqBufRef b_finh = dyn_refs.wrap(args->final_h_out);
        LamqBufRef b_aux  = dyn_refs.wrap(args->aux_out);

        uint32_t aux_total_slots = 0u;
        if (b_aux.buf != nil) {
            uint64_t m = args->aux_capture_mask;
            while (m) { aux_total_slots += (uint32_t)(m & 1ULL); m >>= 1u; }
            if (args->aux_capture_final != 0u) aux_total_slots += 1u;
        }
        uint32_t aux_cur_slot = 0u;
        const bool need_final_norm = (args->compute_last_logits != 0u) || (b_finh.buf != nil) || (args->aux_capture_final != 0u);

        id<MTLBuffer> split_meta = nil;
        if (acc.is_split) {
            split_meta = ps->ensure_split_meta(acc.ctx);
            if (!split_meta) return -4;
        }

        double total_gpu_ms = 0.0;
        uint32_t total_cold_misses = 0u;
        uint64_t total_cold_bytes = 0u;
        args->split_cold_misses_out = 0u;
        args->split_cold_bytes_out = 0u;

        LamqMtl4Pass pass;
        if (async_ple_2cb) {
            if (!pass.begin_aux(acc.ctx, !acc.use_serial)) return -12;
        } else {
            if (!pass.begin(acc.ctx, !acc.use_serial)) return -12;
        }
        bool cb1_chained = false;
        auto barrier = [&]() { pass.barrier(); };

        NSUInteger h_cur_off = L.h_a;
        NSUInteger h_nxt_off = L.h_b;
        const uint32_t start_pos = args->start_pos;
        const uint32_t end_pos = start_pos + T;
        const LamqBufRef dummy{ws, 0, 0};

        // 0. Embed Lookup / Copy + Tile -> h_cur (+ initial h_norm if layer 0 has no PLE)
        {
            Q4Dims cfg{
                T,
                (args->use_x_emb == 0u && acc.has_gpu_embed) ? 1u : 0u,
                (uint32_t)acc.has_gpu_rows,
                l0_has_ple ? 0u : 1u
            };
            pass.set_pso(ps->p_embed_tile);
            pass.set_buf(0, b_xemb);
            pass.set_buf(1, acc.has_gpu_embed ? acc.embed_dense : dummy);
            pass.set_buf(2, acc.embed_rows.buf ? acc.embed_rows : dummy);
            pass.set_buf(3, ws, L.token_ids);
            pass.set_buf(4, acc.layers[0].attn_hc.hc_norm);
            pass.set_buf(5, ws, h_cur_off);
            pass.set_buf(6, ws, L.h_norm);
            pass.set_bytes(7, &cfg, sizeof(cfg));
            pass.dispatch_tgs(MTLSizeMake(T * 4u, 1, 1), MTLSizeMake(256, 1, 1));
            barrier();
        }
        bool h_norm_valid = !l0_has_ple;

        // 1..N: Decoder Layers
        for (uint32_t li = 0u; li < acc.n_layers; ++li) {
            auto &bl = acc.layers[li];

            // --- Optional Batched PLE ---
            if (bl.has_ple) {
                ps->encode_linear(pass, bl.ple_key_proj, T, b_ple.buf, b_ple.offset, ws, L.ple_k);
                ps->encode_linear(pass, bl.ple_val_proj, T, b_ple.buf, b_ple.offset, ws, L.ple_v);
                barrier();

                {
                    Q4Dims cfg{T, 0u, 0u, 0u};
                    pass.set_pso(ps->p_ple_gate);
                    pass.set_buf(0, ws, L.ple_k);
                    pass.set_buf(1, ws, h_cur_off);
                    pass.set_buf(2, ws, L.ple_v);
                    pass.set_buf(3, bl.ple_norm_key);
                    pass.set_buf(4, bl.ple_norm_query);
                    pass.set_buf(5, bl.ple_norm_conv);
                    pass.set_buf(6, ws, L.ple_gv);
                    pass.set_buf(7, ws, L.ple_gvn);
                    pass.set_bytes(8, &cfg, sizeof(cfg));
                    pass.dispatch_tgs(MTLSizeMake(T * 4u, 1, 1), MTLSizeMake(256, 1, 1));
                    barrier();
                }
                {
                    Q4Dims cfg{T, 0u, 0u, 0u};
                    pass.set_pso(ps->p_ple_conv_add);
                    pass.set_buf(0, ws, L.ple_gv);
                    pass.set_buf(1, ws, L.ple_gvn);
                    pass.set_buf(2, bl.ple_conv_w);
                    pass.set_buf(3, c_ple_conv[li]);
                    pass.set_buf(4, ws, h_cur_off);
                    pass.set_bytes(5, &cfg, sizeof(cfg));
                    pass.dispatch_tgs(MTLSizeMake(32, T, 1), MTLSizeMake(256, 1, 1));
                    barrier();
                }
                {
                    Q4Dims cfg{T, 0u, 0u, 0u};
                    pass.set_pso(ps->p_ple_conv_upd);
                    pass.set_buf(0, ws, L.ple_gvn);
                    pass.set_buf(1, c_ple_conv[li]);
                    pass.set_bytes(2, &cfg, sizeof(cfg));
                    pass.dispatch_tgs(MTLSizeMake(32, 1, 1), MTLSizeMake(256, 1, 1));
                    barrier();
                }
                h_norm_valid = false;
            }

            if (!h_norm_valid) {
                Q4Dims cfg{T, 0u, 0u, 0u};
                pass.set_pso(ps->p_hc_group_norm);
                pass.set_buf(0, ws, h_cur_off);
                pass.set_buf(1, bl.attn_hc.hc_norm);
                pass.set_buf(2, ws, L.h_norm);
                pass.set_bytes(3, &cfg, sizeof(cfg));
                pass.dispatch_tgs(MTLSizeMake(T * 4u, 1, 1), MTLSizeMake(256, 1, 1));
                barrier();
                h_norm_valid = true;
            }

            // --- Attention HC Mixer -> h_in[T, 2048], hc_inj[T, 4] ---
            ps->encode_hc(pass, bl.attn_hc, T, ws, L.h_norm, L.h_in, L.hc_inj);
            barrier();

            // Optional DFlash-2 aux hidden capture (runs concurrently with attention projections)
            if (b_aux.buf != nil && li < 64u && ((args->aux_capture_mask >> li) & 1ULL)) {
                Q4Dims cfg{T, 2048u, aux_total_slots * 2048u, aux_cur_slot * 2048u};
                pass.set_pso(ps->p_copy_strided);
                pass.set_buf(0, ws, L.h_in);
                pass.set_buf(1, b_aux);
                pass.set_bytes(2, &cfg, sizeof(cfg));
                pass.dispatch_tgs(MTLSizeMake(8, T, 1), MTLSizeMake(256, 1, 1));
                aux_cur_slot++;
            }

            // --- Attention Block: Batched GDN OR Batched QSA ---
            if (!bl.is_full_attn) {
                int prc = ps->encode_gdn_attn_proj(pass, bl, T, start_pos, ws, args->ane_attn_hook);
                if (prc != 0) return prc;
                barrier();

                // Batched GDN pre-conv + SiLU + Q/K L2 norm (parallel over head & token)
                {
                    Q4Dims cfg{T, bl.gdn_qkvz.M, 0u, 0u};
                    pass.set_pso(ps->p_gdn_pre);
                    pass.set_buf(0, ws, L.qkvz);
                    pass.set_buf(1, c_gdn_conv[li]);
                    pass.set_buf(2, bl.gdn_conv_w);
                    pass.set_buf(3, ws, L.x_gdn);
                    pass.set_bytes(4, &cfg, sizeof(cfg));
                    pass.dispatch_tgs(MTLSizeMake(64, T, 1), MTLSizeMake(128, 1, 1));
                    barrier();
                }
                {
                    Q4Dims cfg{T, bl.gdn_qkvz.M, 0u, 0u};
                    pass.set_pso(ps->p_gdn_conv_upd);
                    pass.set_buf(0, ws, L.qkvz);
                    pass.set_buf(1, c_gdn_conv[li]);
                    pass.set_bytes(2, &cfg, sizeof(cfg));
                    pass.dispatch_tgs(MTLSizeMake(32, 1, 1), MTLSizeMake(256, 1, 1));
                }

                // Chunkwise WY NAX GDN recurrence (C=32, DK=DV=128) updating c_gdn_rec[li] in-place!
                {
                    const uint32_t nc = (T + 31u) >> 5u;
                    Q4Dims cfg{T, 0u, 0u, 0u};
                    pass.set_pso(ps->p_gdn_s1);
                    pass.set_buf(0, ws, L.x_gdn);
                    pass.set_buf(1, ws, L.ab);
                    pass.set_buf(2, bl.gdn_A_exp_neg);
                    pass.set_buf(3, bl.gdn_dt_bias);
                    pass.set_buf(4, ws, L.gdn_T_h);
                    pass.set_buf(5, ws, L.gdn_AQK_h);
                    pass.set_buf(6, ws, L.gdn_fac);
                    pass.set_buf(7, ws, L.gdn_K_h);
                    pass.set_buf(8, ws, L.gdn_Q_h);
                    pass.set_bytes(9, &cfg, sizeof(cfg));
                    pass.dispatch_tgs(MTLSizeMake(nc, 32, 1), MTLSizeMake(128, 1, 1));
                    barrier();

                    pass.set_pso(ps->p_gdn_s2);
                    pass.set_buf(0, ws, L.x_gdn);
                    pass.set_buf(1, ws, L.gdn_T_h);
                    pass.set_buf(2, ws, L.gdn_AQK_h);
                    pass.set_buf(3, ws, L.gdn_fac);
                    pass.set_buf(4, ws, L.gdn_K_h);
                    pass.set_buf(5, ws, L.gdn_Q_h);
                    pass.set_buf(6, c_gdn_rec[li]);
                    pass.set_buf(7, ws, L.y_gdn);
                    pass.set_bytes(8, &cfg, sizeof(cfg));
                    pass.dispatch_tgs(MTLSizeMake(128, 1, 1), MTLSizeMake(128, 1, 1));
                    barrier();
                }

                // GDN post RMSNorm + gate
                {
                    Q4Dims cfg{T, bl.gdn_qkvz.M, 8192u, (uint32_t)bl.gdn_gate_sigmoid};
                    pass.set_pso(ps->p_gdn_post);
                    pass.set_buf(0, ws, L.y_gdn);
                    pass.set_buf(1, ws, L.qkvz);
                    pass.set_buf(2, bl.gdn_norm_w);
                    pass.set_buf(3, ws, L.core);
                    pass.set_bytes(4, &cfg, sizeof(cfg));
                    pass.dispatch_tgs(MTLSizeMake(T * 32u, 1, 1), MTLSizeMake(128, 1, 1));
                    barrier();
                }

                ps->encode_linear(pass, bl.gdn_out_proj, T, ws, L.core, ws, L.a_out);
                barrier();
            } else {
                int prc = ps->encode_qsa_attn_proj(pass, bl, T, start_pos, ws, args->ane_attn_hook);
                if (prc != 0) return prc;
                barrier();

                // Prep Q/Gate, KV Quant+Store, Prep IQ, Update IK (4-way concurrent before barrier!)
                {
                    uint32_t q_meta[5] = {T, start_pos, 0u, 0u, 0u};
                    pass.set_pso(ps->p_qsa_prep_q);
                    pass.set_buf(0, ws, L.q_raw);
                    pass.set_buf(1, bl.qsa_q_norm);
                    pass.set_buf(2, b_cos);
                    pass.set_buf(3, b_sin);
                    pass.set_buf(4, ws, L.q_rot);
                    pass.set_buf(5, ws, L.gate);
                    pass.set_bytes(6, q_meta, sizeof(q_meta));
                    pass.dispatch_tgs(MTLSizeMake(T * 16u, 1, 1), MTLSizeMake(256, 1, 1));
                }
                {
                    uint32_t kv_meta[7] = {T, start_pos, start_pos, cache->cap, 0u, 0u, 0u};
                    pass.set_pso(ps->p_qsa_kv_store[kv_idx_mode]);
                    pass.set_buf(0, ws, L.kv_idx);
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
                    uint32_t iq_meta[5] = {T, start_pos, 0u, 0u, 0u};
                    pass.set_pso(ps->p_qsa_prep_iq);
                    pass.set_buf(0, ws, L.kv_idx);
                    pass.set_buf(1, bl.qsa_idx_q_norm);
                    pass.set_buf(2, b_cos);
                    pass.set_buf(3, b_sin);
                    pass.set_buf(4, ws, L.iq_rot);
                    pass.set_bytes(5, iq_meta, sizeof(iq_meta));
                    pass.dispatch_tgs(MTLSizeMake(T * 4u, 1, 1), MTLSizeMake(128, 1, 1));
                }
                {
                    uint32_t ik_meta[6] = {T, start_pos, cache->raw_ring, 0u, 0u, 128u};
                    q4_internal_invalidate_qsa_key(eng, bl.qsa_slot, start_pos);
                    pass.set_pso(ps->p_qsa_update_ik);
                    pass.set_buf(0, ws, L.kv_idx);
                    pass.set_buf(1, bl.qsa_idx_k_norm);
                    pass.set_buf(2, b_cos);
                    pass.set_buf(3, b_sin);
                    pass.set_buf(4, c_qraw[li]);
                    pass.set_buf(5, c_qcmp[li]);
                    pass.set_buf(6, dummy);
                    pass.set_buf(7, dummy);
                    pass.set_bytes(8, ik_meta, sizeof(ik_meta));
                    pass.dispatch_tgs(MTLSizeMake(1, 1, 1), MTLSizeMake(128, 1, 1));
                }
                barrier();

                const uint32_t n_groups = end_pos / acc.indexer_gs;
                const bool is_sparse = (end_pos > acc.indexer_budget) && (n_groups > 0u);
                const uint32_t keep = std::min<uint32_t>(acc.indexer_budget / acc.indexer_gs, n_groups);
                const uint32_t n_pairs = (T + 1u) >> 1u;

                if (is_sparse) {
                    const uint32_t max_rows_per_tile = std::max<uint32_t>(
                        1u, (uint32_t)(kQsaScoresCapBytes / ((size_t)n_groups * 4u))
                    );
                    const uint32_t score_tile = std::min<uint32_t>(T, max_rows_per_tile);
                    const bool use_top512 = (keep == 512u && n_groups > 512u && n_groups <= 131072u &&
                                             ps->p_qsa_top512.maxTotalThreadsPerThreadgroup >= 512u);
                    const bool write_peaks = use_top512 && (n_groups > 8192u);

                    for (uint32_t t_sub = 0u; t_sub < T; t_sub += score_tile) {
                        const uint32_t n_sub = std::min<uint32_t>(score_tile, T - t_sub);
                        {
                            Q4Dims scfg{n_sub, start_pos + t_sub, n_groups, write_peaks ? 1u : 0u};
                            pass.set_pso(ps->p_qsa_score_nax);
                            pass.set_buf(0, ws, L.iq_rot + (NSUInteger)t_sub * 4u * 128u * 2u);
                            pass.set_buf(1, c_qcmp[li]);
                            pass.set_buf(2, ws, L.qsa_scores);
                            pass.set_buf(3, ws, L.qsa_peaks);
                            pass.set_bytes(4, &scfg, sizeof(scfg));
                            pass.dispatch_tgs(
                                MTLSizeMake((n_groups + 63u) / 64u, (n_sub + 63u) / 64u, 1),
                                MTLSizeMake(128, 1, 1)
                            );
                            barrier();
                        }
                        {
                            const NSUInteger gid_off = L.group_ids + (NSUInteger)t_sub * keep * 4u;
                            Q4Dims kcfg{n_sub, n_groups, keep, 0u};
                            if (use_top512) {
                                pass.set_pso(ps->p_qsa_top512);
                                pass.set_buf(0, ws, L.qsa_scores);
                                pass.set_buf(1, ws, L.qsa_peaks);
                                pass.set_buf(2, ws, gid_off);
                                pass.set_bytes(3, &kcfg, sizeof(kcfg));
                                pass.dispatch_tgs(MTLSizeMake(n_sub, 1, 1), MTLSizeMake(512, 1, 1));
                            } else {
                                pass.set_pso(ps->p_qsa_topk);
                                pass.set_buf(0, ws, L.qsa_scores);
                                pass.set_buf(1, ws, gid_off);
                                pass.set_bytes(2, &kcfg, sizeof(kcfg));
                                pass.dispatch_tgs(MTLSizeMake(n_sub, 1, 1), MTLSizeMake(256, 1, 1));
                            }
                            barrier();
                        }
                    }

                    // Pairwise 2-query union for BQ=2 NAX Flash SDPA
                    {
                        uint32_t umeta[4] = {T, start_pos, keep, 1024u};
                        pass.set_pso(ps->p_qsa_union_bq2);
                        pass.set_buf(0, ws, L.group_ids);
                        pass.set_buf(1, ws, L.u_packed);
                        pass.set_buf(2, ws, L.u_counts);
                        pass.set_bytes(3, umeta, sizeof(umeta));
                        pass.dispatch_tgs(MTLSizeMake(n_pairs, 1, 1), MTLSizeMake(256, 1, 1));
                        barrier();
                    }
                }

                // Metal 4 NAX BQ=2 Flash SDPA (Dense or Sparse) with fused * sigmoid(gate) -> attn_gated[T, 4096]!
                {
                    uint32_t smeta[4] = {T, start_pos, cache->cap, 1024u};
                    pass.set_pso(is_sparse ? ps->p_qsa_sparse_sdpa[kv_idx_mode] : ps->p_qsa_dense_sdpa[kv_idx_mode]);
                    pass.set_buf(0, ws, L.q_rot);
                    pass.set_buf(1, c_kc[li]);
                    pass.set_buf(2, c_ks[li]);
                    pass.set_buf(3, c_kb[li]);
                    pass.set_buf(4, c_vc[li]);
                    pass.set_buf(5, c_vs[li]);
                    pass.set_buf(6, c_vb[li]);
                    pass.set_buf(7, ws, L.u_packed);
                    pass.set_buf(8, ws, L.u_counts);
                    pass.set_buf(9, ws, L.gate);
                    pass.set_buf(10, ws, L.attn_gated);
                    pass.set_bytes(11, smeta, sizeof(smeta));
                    pass.dispatch_tgs(MTLSizeMake(1, n_pairs, 2), MTLSizeMake(128, 1, 1));
                    barrier();
                }

                ps->encode_linear(pass, bl.qsa_o_proj, T, ws, L.attn_gated, ws, L.a_out);
                barrier();
            }

            // --- Post-Attention HC Combine + Fused MLP hc_norm ---
            {
                Q4Dims cfg{T, 1u, 0u, 0u};
                pass.set_pso(ps->p_hc_combine_norm);
                pass.set_buf(0, ws, h_cur_off);
                pass.set_buf(1, ws, L.a_out);
                pass.set_buf(2, ws, L.hc_inj);
                pass.set_buf(3, bl.mlp_hc.hc_norm);
                pass.set_buf(4, ws, h_nxt_off);
                pass.set_buf(5, ws, L.h_norm);
                pass.set_bytes(6, &cfg, sizeof(cfg));
                pass.dispatch_tgs(MTLSizeMake(T * 4u, 1, 1), MTLSizeMake(256, 1, 1));
                barrier();
                std::swap(h_cur_off, h_nxt_off);
            }

            // --- MLP HC Mixer -> h_in[T, 2048], hc_inj[T, 4] ---
            ps->encode_hc(pass, bl.mlp_hc, T, ws, L.h_norm, L.h_in, L.hc_inj);
            barrier();

            // --- 256-Expert MoE + Shared Expert ---
            ps->encode_linear(pass, bl.sh_gu, T, ws, L.h_in, ws, L.sh_gu);
            ps->encode_bf16_raw(pass, bl.sh_gate_w, T, 1u, 2048u, ws, L.h_in, ws, L.sh_gate);
            ps->encode_router(pass, bl.router_w, bl.router_w_bf16 != 0, T, ws, L.h_in, ws, L.r_logits);
            {
                pass.set_pso(ps->p_rht2048);
                pass.set_buf(0, ws, L.h_in);
                pass.set_buf(1, bl.gu_s_in);
                pass.set_buf(2, ws, L.xr_gu);
                pass.dispatch_tgs(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
            }
            barrier();

            {
                Q4Dims cfg{T, 0u, 0u, 0u};
                pass.set_pso(ps->p_sh_swiglu);
                pass.set_buf(0, ws, L.sh_gu);
                pass.set_buf(1, ws, L.sh_mid);
                pass.set_bytes(2, &cfg, sizeof(cfg));
                pass.dispatch_tgs(MTLSizeMake(T * 2u, 1, 1), MTLSizeMake(256, 1, 1));
            }
            {
                pass.set_pso(ps->p_router_top8);
                pass.set_buf(0, ws, L.r_logits);
                pass.set_buf(1, ws, L.r_eids);
                pass.set_buf(2, ws, L.r_topw);
                pass.dispatch_tgs(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
            }
            barrier();

            ps->encode_linear(pass, bl.sh_dn, T, ws, L.sh_mid, ws, L.sh_dn);

            if (bl.split.is_split) {
                // Commit CB_A so CPU can read r_eids[T * 8] and stream cold experts ONCE per chunk!
                if (pass.commit_and_wait() != 0) return -20;
                total_gpu_ms += acc.ctx->last_gpu_ms;

                auto &spl = bl.split;
                const uint32_t n_slots = T * 8u;
                const uint32_t *eids_ptr = (const uint32_t *)(ws_base + L.r_eids);
                uint8_t *meta_base = (uint8_t *)[split_meta contents];
                const bool use_pread = (args->split_io_mode != 0u);

                // Count & group all T * 8 slots by global expert ID
                uint32_t exp_cnt[256] = {0};
                for (uint32_t s = 0u; s < n_slots; ++s) {
                    exp_cnt[eids_ptr[s] & 255u]++;
                }
                std::vector<uint32_t> exp_off(257u, 0u);
                for (uint32_t e = 0u; e < 256u; ++e) exp_off[e + 1u] = exp_off[e] + exp_cnt[e];
                std::vector<uint32_t> exp_cur(exp_off.begin(), exp_off.begin() + 256u);
                std::vector<uint32_t> orig_slots_flat(n_slots);
                for (uint32_t s = 0u; s < n_slots; ++s) {
                    const uint32_t e = eids_ptr[s] & 255u;
                    orig_slots_flat[exp_cur[e]++] = s;
                }

                std::vector<uint32_t> res_global, res_local;
                std::vector<uint32_t> cold_eids;
                res_global.reserve(256u);
                res_local.reserve(256u);
                cold_eids.reserve(256u);
                for (uint32_t e = 0u; e < 256u; ++e) {
                    if (exp_cnt[e] == 0u) continue;
                    if (!spl.has_dyn_pool) {
                        const int32_t hid = spl.hot_id_map[e];
                        if (hid >= 0) {
                            res_global.push_back(e);
                            res_local.push_back((uint32_t)hid);
                        } else {
                            cold_eids.push_back(e);
                        }
                    } else {
                        const int32_t rs = spl.resident_slot[e];
                        if (rs != -1) {
                            if (rs >= 0) {
                                spl.tick++;
                                spl.slot_ticks[(size_t)rs] = spl.tick;
                                spl.hits++;
                            }
                            res_global.push_back(e);
                            res_local.push_back(e);
                        } else {
                            spl.misses++;
                            cold_eids.push_back(e);
                        }
                    }
                }

                // Partition cold_eids into waves capped at <= 32 MB each (each cold expert read ONCE!)
                struct ColdWaveDesc {
                    std::vector<uint32_t> eids;
                    size_t bytes = 0;
                };
                std::vector<ColdWaveDesc> waves;
                if (!cold_eids.empty()) {
                    // Sort cold experts by file offset for sequential NVMe/mmap locality!
                    std::sort(cold_eids.begin(), cold_eids.end(), [&](uint32_t a, uint32_t b) {
                        return spl.cold_file_off[a] < spl.cold_file_off[b];
                    });
                    ColdWaveDesc cur;
                    for (uint32_t e : cold_eids) {
                        const size_t nb = spl.cold_nbytes[e];
                        if (!cur.eids.empty() && cur.bytes + nb > kSplitColdWaveMax) {
                            waves.push_back(std::move(cur));
                            cur = ColdWaveDesc{};
                        }
                        cur.eids.push_back(e);
                        cur.bytes += nb;
                    }
                    if (!cur.eids.empty()) waves.push_back(std::move(cur));
                }

                auto load_cold_wave = [&](const ColdWaveDesc &w, size_t meta_off, id<MTLBuffer> __strong &out_cbuf) -> bool {
                    out_cbuf = ps->ensure_cold_wave(acc.ctx, w.bytes);
                    if (!out_cbuf) return false;
                    uint8_t *c_base = (uint8_t *)[out_cbuf contents];
                    uint8_t *hb = meta_base + meta_off;
                    uint32_t *c_gc = (uint32_t *)(hb + Q4SplitWaveMetaOffsets::kGuCoff);
                    uint32_t *c_gs = (uint32_t *)(hb + Q4SplitWaveMetaOffsets::kGuSoff);
                    uint32_t *c_dc = (uint32_t *)(hb + Q4SplitWaveMetaOffsets::kDnCoff);
                    uint32_t *c_ds = (uint32_t *)(hb + Q4SplitWaveMetaOffsets::kDnSoff);
                    uint32_t *c_sg = (uint32_t *)(hb + Q4SplitWaveMetaOffsets::kSignOff);
                    std::vector<Q4ColdReadReq> reqs(w.eids.size());
                    size_t pos = 0u;
                    for (size_t i = 0u; i < w.eids.size(); ++i) {
                        const uint32_t e = w.eids[i];
                        const uint32_t nb = spl.cold_nbytes[e];
                        const uint32_t *lay_e = spl.cold_layout + (size_t)e * 5u;
                        c_gc[i] = (uint32_t)((pos + lay_e[0]) >> 2u);
                        c_gs[i] = (uint32_t)((pos + lay_e[1]) >> 1u);
                        c_dc[i] = (uint32_t)((pos + lay_e[2]) >> 2u);
                        c_ds[i] = (uint32_t)((pos + lay_e[3]) >> 1u);
                        c_sg[i] = (uint32_t)((pos + lay_e[4]) >> 2u);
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
                    total_cold_misses += (uint32_t)w.eids.size();
                    total_cold_bytes += (uint64_t)w.bytes;
                    return q4_read_cold_parallel(reqs.data(), (uint32_t)reqs.size());
                };

                const bool has_res = !res_global.empty();
                const bool has_cold = !waves.empty();

                if (has_res && has_cold) {
                    // Overlap Resident Hot/Pool GPU wave (meta_A) with parallel CPU read of Cold Wave 0 (meta_B)!
                    Q4SplitWaveCounts res_cnt = build_split_wave_meta_cpu(
                        res_global, res_local, exp_off, orig_slots_flat, spl.gu_fid, spl.dn_fid, meta_base
                    );
                    if (!pass.begin(acc.ctx, !acc.use_serial)) return -12;
                    if (!spl.has_dyn_pool) {
                        ps->encode_split_wave(
                            pass, ws, split_meta, 0u, res_cnt,
                            spl.hot_gu_codes, spl.hot_gu_scales, spl.hot_gu_coff, spl.hot_gu_soff, spl.gu_luts,
                            spl.hot_dn_codes, spl.hot_dn_scales, spl.hot_dn_coff, spl.hot_dn_soff, spl.dn_luts,
                            spl.hot_sign_bits, spl.hot_sign_offs
                        );
                    } else {
                        ps->encode_split_wave(
                            pass, ws, split_meta, 0u, res_cnt,
                            spl.pool_words, spl.pool_words, spl.pool_gu_coff, spl.pool_gu_soff, spl.gu_luts,
                            spl.pool_words, spl.pool_words, spl.pool_dn_coff, spl.pool_dn_soff, spl.dn_luts,
                            spl.pool_words, spl.pool_sign_off
                        );
                    }
                    if (pass.commit_async() != 0) return -20;

                    id<MTLBuffer> cbuf = nil;
                    const bool w0_ok = load_cold_wave(waves[0], kSplitMetaHalfSize, cbuf);
                    std::vector<uint32_t> loc0(waves[0].eids.size());
                    for (size_t i = 0u; i < loc0.size(); ++i) loc0[i] = (uint32_t)i;
                    Q4SplitWaveCounts w0_cnt = build_split_wave_meta_cpu(
                        waves[0].eids, loc0, exp_off, orig_slots_flat, spl.gu_fid, spl.dn_fid,
                        meta_base + kSplitMetaHalfSize
                    );
                    if (pass.wait() != 0) return -20;
                    total_gpu_ms += acc.ctx->last_gpu_ms;
                    if (!w0_ok) return -25;

                    for (size_t wi = 0u; wi < waves.size(); ++wi) {
                        const size_t moff = kSplitMetaHalfSize;
                        Q4SplitWaveCounts wcnt = w0_cnt;
                        if (wi > 0u) {
                            if (!load_cold_wave(waves[wi], moff, cbuf)) return -25;
                            std::vector<uint32_t> loc(waves[wi].eids.size());
                            for (size_t i = 0u; i < loc.size(); ++i) loc[i] = (uint32_t)i;
                            wcnt = build_split_wave_meta_cpu(
                                waves[wi].eids, loc, exp_off, orig_slots_flat, spl.gu_fid, spl.dn_fid,
                                meta_base + moff
                            );
                        }
                        if (!pass.begin(acc.ctx, !acc.use_serial)) return -12;
                        LamqBufRef c_ref{cbuf, 0, (NSUInteger)ps->cold_wave_cap};
                        LamqBufRef c_gc{split_meta, moff + Q4SplitWaveMetaOffsets::kGuCoff, 1024u};
                        LamqBufRef c_gs{split_meta, moff + Q4SplitWaveMetaOffsets::kGuSoff, 1024u};
                        LamqBufRef c_dc{split_meta, moff + Q4SplitWaveMetaOffsets::kDnCoff, 1024u};
                        LamqBufRef c_ds{split_meta, moff + Q4SplitWaveMetaOffsets::kDnSoff, 1024u};
                        LamqBufRef c_sg{split_meta, moff + Q4SplitWaveMetaOffsets::kSignOff, 1024u};
                        ps->encode_split_wave(
                            pass, ws, split_meta, moff, wcnt,
                            c_ref, c_ref, c_gc, c_gs, spl.gu_luts,
                            c_ref, c_ref, c_dc, c_ds, spl.dn_luts,
                            c_ref, c_sg
                        );
                        if (wi + 1u < waves.size()) {
                            if (pass.commit_and_wait() != 0) return -20;
                            total_gpu_ms += acc.ctx->last_gpu_ms;
                        }
                    }
                    barrier();
                } else if (has_cold) {
                    id<MTLBuffer> cbuf = nil;
                    for (size_t wi = 0u; wi < waves.size(); ++wi) {
                        const size_t moff = kSplitMetaHalfSize;
                        if (!load_cold_wave(waves[wi], moff, cbuf)) return -25;
                        std::vector<uint32_t> loc(waves[wi].eids.size());
                        for (size_t i = 0u; i < loc.size(); ++i) loc[i] = (uint32_t)i;
                        Q4SplitWaveCounts wcnt = build_split_wave_meta_cpu(
                            waves[wi].eids, loc, exp_off, orig_slots_flat, spl.gu_fid, spl.dn_fid,
                            meta_base + moff
                        );
                        if (!pass.begin(acc.ctx, !acc.use_serial)) return -12;
                        LamqBufRef c_ref{cbuf, 0, (NSUInteger)ps->cold_wave_cap};
                        LamqBufRef c_gc{split_meta, moff + Q4SplitWaveMetaOffsets::kGuCoff, 1024u};
                        LamqBufRef c_gs{split_meta, moff + Q4SplitWaveMetaOffsets::kGuSoff, 1024u};
                        LamqBufRef c_dc{split_meta, moff + Q4SplitWaveMetaOffsets::kDnCoff, 1024u};
                        LamqBufRef c_ds{split_meta, moff + Q4SplitWaveMetaOffsets::kDnSoff, 1024u};
                        LamqBufRef c_sg{split_meta, moff + Q4SplitWaveMetaOffsets::kSignOff, 1024u};
                        ps->encode_split_wave(
                            pass, ws, split_meta, moff, wcnt,
                            c_ref, c_ref, c_gc, c_gs, spl.gu_luts,
                            c_ref, c_ref, c_dc, c_ds, spl.dn_luts,
                            c_ref, c_sg
                        );
                        if (wi + 1u < waves.size()) {
                            if (pass.commit_and_wait() != 0) return -20;
                            total_gpu_ms += acc.ctx->last_gpu_ms;
                        }
                    }
                    barrier();
                } else {
                    Q4SplitWaveCounts res_cnt = build_split_wave_meta_cpu(
                        res_global, res_local, exp_off, orig_slots_flat, spl.gu_fid, spl.dn_fid, meta_base
                    );
                    if (!pass.begin(acc.ctx, !acc.use_serial)) return -12;
                    if (!spl.has_dyn_pool) {
                        ps->encode_split_wave(
                            pass, ws, split_meta, 0u, res_cnt,
                            spl.hot_gu_codes, spl.hot_gu_scales, spl.hot_gu_coff, spl.hot_gu_soff, spl.gu_luts,
                            spl.hot_dn_codes, spl.hot_dn_scales, spl.hot_dn_coff, spl.hot_dn_soff, spl.dn_luts,
                            spl.hot_sign_bits, spl.hot_sign_offs
                        );
                    } else {
                        ps->encode_split_wave(
                            pass, ws, split_meta, 0u, res_cnt,
                            spl.pool_words, spl.pool_words, spl.pool_gu_coff, spl.pool_gu_soff, spl.gu_luts,
                            spl.pool_words, spl.pool_words, spl.pool_dn_coff, spl.pool_dn_soff, spl.dn_luts,
                            spl.pool_words, spl.pool_sign_off
                        );
                    }
                    barrier();
                }
            } else {
                // Packed MoE (F456 OR Periodic): 100% GPU sort + format-grouped NAX GEMMs in ONE CB!
                const uint32_t n_slots = T * 8u;
                {
                    Q4Dims scfg{n_slots, 32u, 0u, 0u};
                    pass.set_pso(ps->p_moe_sort_plan);
                    pass.set_buf(0, ws, L.r_eids);
                    pass.set_buf(1, bl.gu_side.exp_fid);
                    pass.set_buf(2, bl.dn_side.exp_fid);
                    pass.set_buf(3, ws, L.moe_slot_order);
                    pass.set_buf(4, ws, L.moe_sorted_eids);
                    pass.set_buf(5, ws, L.moe_gu_units);
                    pass.set_buf(6, ws, L.moe_dn_units);
                    pass.set_buf(7, ws, L.moe_indirect);
                    pass.set_bytes(8, &scfg, sizeof(scfg));
                    pass.dispatch_tgs(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
                    barrier();
                }

                // Routed MoE Gate/Up -> gu_out[0..n_slots-1, 1024] (sorted!)
                if (bl.gu_side.f456_mask != 0u) {
                    pass.set_pso(ps->p_moe_f456_gu);
                    pass.set_buf(0, ws, L.xr_gu);
                    pass.set_buf(1, bl.gu_side.codes);
                    pass.set_buf(2, bl.gu_side.scales);
                    pass.set_buf(3, bl.gu_side.exp_code_off);
                    pass.set_buf(4, bl.gu_side.exp_scale_off);
                    pass.set_buf(5, bl.gu_side.luts[4].buf ? bl.gu_side.luts[4] : dummy);
                    pass.set_buf(6, bl.gu_side.luts[5].buf ? bl.gu_side.luts[5] : dummy);
                    pass.set_buf(7, bl.gu_side.luts[6].buf ? bl.gu_side.luts[6] : dummy);
                    pass.set_buf(8, ws, L.moe_gu_units);
                    pass.set_buf(9, ws, L.moe_slot_order);
                    pass.set_buf(10, ws, L.gu_out);
                    pass.dispatch_indirect(ws, L.moe_indirect, MTLSizeMake(128, 1, 1));
                } else {
                    pass.set_pso(ps->p_moe_per_gu);
                    pass.set_buf(0, ws, L.xr_gu);
                    pass.set_buf(1, bl.gu_side.codes);
                    pass.set_buf(2, bl.gu_side.scales);
                    pass.set_buf(3, bl.gu_side.exp_code_off);
                    pass.set_buf(4, bl.gu_side.exp_scale_off);
                    pass.set_buf(5, bl.gu_side.luts[6]);
                    pass.set_buf(6, ws, L.moe_gu_units);
                    pass.set_buf(7, ws, L.moe_slot_order);
                    pass.set_buf(8, ws, L.gu_out);
                    pass.dispatch_indirect(ws, L.moe_indirect, MTLSizeMake(128, 1, 1));
                }
                barrier();

                // Sorted SwiGLU + RHT-512 -> xr_dn[0..n_slots-1, 512] (sorted!)
                {
                    pass.set_pso(ps->p_swiglu_rht512);
                    pass.set_buf(0, ws, L.gu_out);
                    pass.set_buf(1, bl.dn_s_in_all);
                    pass.set_buf(2, ws, L.moe_sorted_eids);
                    pass.set_buf(3, ws, L.xr_dn);
                    pass.dispatch_tgs(MTLSizeMake(n_slots, 1, 1), MTLSizeMake(256, 1, 1));
                    barrier();
                }

                // Routed MoE Down -> dn_out[orig_slot, 2048] (original router slot order!)
                if (bl.dn_side.f456_mask != 0u) {
                    pass.set_pso(ps->p_moe_f456_dn);
                    pass.set_buf(0, ws, L.xr_dn);
                    pass.set_buf(1, bl.dn_side.codes);
                    pass.set_buf(2, bl.dn_side.scales);
                    pass.set_buf(3, bl.dn_side.exp_code_off);
                    pass.set_buf(4, bl.dn_side.exp_scale_off);
                    pass.set_buf(5, bl.dn_side.luts[4].buf ? bl.dn_side.luts[4] : dummy);
                    pass.set_buf(6, bl.dn_side.luts[5].buf ? bl.dn_side.luts[5] : dummy);
                    pass.set_buf(7, bl.dn_side.luts[6].buf ? bl.dn_side.luts[6] : dummy);
                    pass.set_buf(8, ws, L.moe_dn_units);
                    pass.set_buf(9, ws, L.moe_slot_order);
                    pass.set_buf(10, ws, L.dn_out);
                    pass.dispatch_indirect(ws, L.moe_indirect + 16u, MTLSizeMake(128, 1, 1));
                } else {
                    pass.set_pso(ps->p_moe_per_dn);
                    pass.set_buf(0, ws, L.xr_dn);
                    pass.set_buf(1, bl.dn_side.codes);
                    pass.set_buf(2, bl.dn_side.scales);
                    pass.set_buf(3, bl.dn_side.exp_code_off);
                    pass.set_buf(4, bl.dn_side.exp_scale_off);
                    pass.set_buf(5, bl.dn_side.luts[6]);
                    pass.set_buf(6, ws, L.moe_dn_units);
                    pass.set_buf(7, ws, L.moe_slot_order);
                    pass.set_buf(8, ws, L.dn_out);
                    pass.dispatch_indirect(ws, L.moe_indirect + 16u, MTLSizeMake(128, 1, 1));
                }
                barrier();
            }

            // --- Fused MoE Reduce + Gated Shared Add + Post-MLP HC Combine + Next hc_norm ---
            LamqBufRef nxt_norm = dummy;
            bool do_nxt_norm = false;
            if (li + 1u < acc.n_layers) {
                if (!acc.layers[li + 1u].has_ple) {
                    nxt_norm = acc.layers[li + 1u].attn_hc.hc_norm;
                    do_nxt_norm = true;
                }
            } else if (need_final_norm) {
                nxt_norm = acc.final_mixer->hc_norm;
                do_nxt_norm = true;
            }
            {
                const bool round_injection = bl.split.is_split && !do_nxt_norm;
                Q4Dims cfg{T, do_nxt_norm ? 1u : 0u, round_injection ? 1u : 0u, 0u};
                pass.set_pso(ps->p_moe_reduce_hc_shared);
                pass.set_buf(0, ws, L.dn_out);
                pass.set_buf(1, ws, L.r_topw);
                pass.set_buf(2, ws, L.sh_dn);
                pass.set_buf(3, ws, L.sh_gate);
                pass.set_buf(4, ws, h_cur_off);
                pass.set_buf(5, ws, L.hc_inj);
                pass.set_buf(6, nxt_norm);
                pass.set_buf(7, ws, h_nxt_off);
                pass.set_buf(8, ws, L.h_norm);
                pass.set_bytes(9, &cfg, sizeof(cfg));
                pass.dispatch_tgs(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
                barrier();
                std::swap(h_cur_off, h_nxt_off);
                h_norm_valid = do_nxt_norm;
            }

            // Async PLE overlap: commit Layer 0 on aux CB0, then chain Layers 1..N on CB1
            if (li == 0u && async_ple_2cb) {
                if (pass.commit_async() != 0) return -20;
                const uint64_t l0_sig = pass.async_sig;
                if (!pass.begin_chained(acc.ctx, l0_sig, !acc.use_serial)) {
                    pass.wait();
                    return -12;
                }
                cb1_chained = true;
            } else if (li == 0u && async_ple_split) {
                if (pass.commit_and_wait() != 0) return -20;
                total_gpu_ms += acc.ctx->last_gpu_ms;
                if (args->ple_fill_cb(args->ple_fill_user, ws_base + L.ple_emb) != 0) return -26;
                if (!pass.begin(acc.ctx, !acc.use_serial)) return -12;
            }
        }

        // Optional wide_h_out copy [T, 8192] (for MTP!)
        if (b_wide.buf != nil) {
            Q4Dims cfg{T, 8192u, 8192u, 0u};
            pass.set_pso(ps->p_copy_strided);
            pass.set_buf(0, ws, h_cur_off);
            pass.set_buf(1, b_wide);
            pass.set_bytes(2, &cfg, sizeof(cfg));
            pass.dispatch_tgs(MTLSizeMake(32, T, 1), MTLSizeMake(256, 1, 1));
        }

        // Optional Final Mixer + Last-Token Logits / final_h_out / aux_capture_final
        if (need_final_norm) {
            const bool need_all_final = (b_finh.buf != nil) || (args->aux_capture_final != 0u);
            const uint32_t T_fin = need_all_final ? T : 1u;
            const NSUInteger h_norm_fin_off = need_all_final ? L.h_norm : (L.h_norm + (NSUInteger)(T - 1u) * 8192u * 2u);
            ps->encode_hc(pass, *acc.final_mixer, T_fin, ws, h_norm_fin_off, L.a_out, L.hc_inj);
            barrier();

            if (b_finh.buf != nil) {
                Q4Dims cfg{T, 2048u, 2048u, 0u};
                pass.set_pso(ps->p_copy_strided);
                pass.set_buf(0, ws, L.a_out);
                pass.set_buf(1, b_finh);
                pass.set_bytes(2, &cfg, sizeof(cfg));
                pass.dispatch_tgs(MTLSizeMake(8, T, 1), MTLSizeMake(256, 1, 1));
            }
            if (b_aux.buf != nil && args->aux_capture_final != 0u) {
                Q4Dims cfg{T, 2048u, aux_total_slots * 2048u, aux_cur_slot * 2048u};
                pass.set_pso(ps->p_copy_strided);
                pass.set_buf(0, ws, L.a_out);
                pass.set_buf(1, b_aux);
                pass.set_bytes(2, &cfg, sizeof(cfg));
                pass.dispatch_tgs(MTLSizeMake(8, T, 1), MTLSizeMake(256, 1, 1));
            }
            if (args->compute_last_logits != 0u && b_logits.buf != nil) {
                const NSUInteger last_hf_off = L.a_out + (NSUInteger)(T_fin - 1u) * 2048u * 2u;
                int lrc = q4_internal_encode_last_logits(eng, pass, ws, last_hf_off, b_logits);
                if (lrc != 0) {
                    pass.discard();
                    return lrc;
                }
            }
        }

        if (cb1_chained) {
            if (args->ple_fill_cb(args->ple_fill_user, ws_base + L.ple_emb) != 0) {
                pass.discard();
                return -26;
            }
        }

        int rc = pass.commit_and_wait();
        if (rc == 0 && acc.is_split) {
            total_gpu_ms += acc.ctx->last_gpu_ms;
            acc.ctx->last_gpu_ms = total_gpu_ms;
            args->split_cold_misses_out = total_cold_misses;
            args->split_cold_bytes_out = total_cold_bytes;
        }
        return (rc == 0) ? 0 : -20;
    }
}

int q4_engine_prefill_chunk_ane_2x(
    Q4NativeEngine *eng,
    Q4AneContext *ane,
    const Q4CacheDesc *cache,
    Q4PrefillArgs *args
) {
    if (!eng || !ane || !cache || !args) return -1;
    Q4PrefillAccess acc;
    if (!q4_internal_get_prefill_access(eng, acc)) return -1;
    if (!acc.ctx->supports_metal4) return -10;
    if (acc.is_split != 0) return -13;

    const uint32_t T = args->T;
    if (T != 512u && T != 1024u) return -2;
    const uint32_t M = T >> 1u;
    const int kv_idx_mode = (cache->kv_bits == 0u) ? 0 : (cache->kv_bits == 8u ? 1 : (cache->kv_bits == 4u ? 2 : -1));
    if (kv_idx_mode < 0) return -3;
    if (args->start_pos + T > cache->cap) return -2;
    if (args->use_x_emb == 0u && (!acc.has_gpu_embed || !args->token_ids)) return -2;
    if (args->use_x_emb != 0u && !args->x_emb_cpu && args->x_emb.ptr == 0u) return -2;

    @autoreleasepool {
        const double t_total_start = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        auto steady_ms = []() -> double {
            return std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        };

        if (!*acc.prefill_slot) *acc.prefill_slot = new Q4PrefillState();
        Q4PrefillState *ps = *acc.prefill_slot;
        if (!ps->cache_psos(acc.ctx)) return -11;

        id<MTLBuffer> ws = ps->ensure_workspace(acc.ctx, M, false, acc.n_ple > 0u);
        if (!ws) return -4;
        const size_t qsa_raw_cap = std::max<size_t>(4096u, (size_t)cache->raw_ring * 256u);
        id<MTLBuffer> ane2x = ps->ensure_ane2x(acc.ctx, M, acc.n_ple > 0u, qsa_raw_cap);
        if (!ane2x) return -4;

        Q4AneSlotBuffers ane_slots[2];
        id<MTLBuffer> w_scales_buf = nil;
        const uint32_t *w_scale_offs = nullptr;
        id<MTLSharedEvent> gpu_ready_ev = nil;
        uint64_t gpu_sig = 0u;
        uint32_t fault_mode = 0u;
        if (!q4_ane_internal_prepare_2x(
                ane, acc.ctx, M, acc.n_layers, ane_slots, w_scales_buf, w_scale_offs,
                gpu_ready_ev, gpu_sig, fault_mode)) {
            return -14;
        }

        uint8_t *ws_base = (uint8_t *)[ws contents];
        uint8_t *ane2x_base = (uint8_t *)[ane2x contents];
        uint32_t *status_ptr = (uint32_t *)[ane_slots[0].status_buf contents];
        const auto &L = ps->lay;
        const auto &A = ps->ane_lay;
        if (acc.delta_count) *acc.delta_count = 0u;

        // Wrap persistent cache planes
        auto b_cos = acc.ctx->wrap(cache->cos_table, true);
        auto b_sin = acc.ctx->wrap(cache->sin_table, true);
        if (!b_cos.buf || !b_sin.buf) return -6;

        std::vector<LamqBufRef> c_gdn_conv(acc.n_layers), c_gdn_rec(acc.n_layers), c_ple_conv(acc.n_layers);
        std::vector<LamqBufRef> c_kc(acc.n_layers), c_ks(acc.n_layers), c_kb(acc.n_layers);
        std::vector<LamqBufRef> c_vc(acc.n_layers), c_vs(acc.n_layers), c_vb(acc.n_layers);
        std::vector<LamqBufRef> c_qraw(acc.n_layers), c_qcmp(acc.n_layers);
        for (uint32_t li = 0u; li < acc.n_layers; ++li) {
            const auto &bl = acc.layers[li];
            if (bl.has_ple) {
                c_ple_conv[li] = acc.ctx->wrap(cache->ple_conv[li], true);
                if (!c_ple_conv[li].buf) return -7;
            }
            if (!bl.is_full_attn) {
                c_gdn_conv[li] = acc.ctx->wrap(cache->gdn_conv[li], true);
                c_gdn_rec[li]  = acc.ctx->wrap(cache->gdn_rec[li], true);
                if (!c_gdn_conv[li].buf || !c_gdn_rec[li].buf) return -8;
            } else {
                c_kc[li]   = acc.ctx->wrap(cache->k_cache[li], true);
                c_vc[li]   = acc.ctx->wrap(cache->v_cache[li], true);
                c_qraw[li] = acc.ctx->wrap(cache->qsa_k_raw[li], true);
                c_qcmp[li] = acc.ctx->wrap(cache->qsa_k_cmp[li], true);
                if (!c_kc[li].buf || !c_vc[li].buf || !c_qraw[li].buf || !c_qcmp[li].buf) return -10;
                if (cache->kv_bits != 0u) {
                    c_ks[li] = acc.ctx->wrap(cache->k_scale[li], true);
                    c_kb[li] = acc.ctx->wrap(cache->k_bias[li], true);
                    c_vs[li] = acc.ctx->wrap(cache->v_scale[li], true);
                    c_vb[li] = acc.ctx->wrap(cache->v_bias[li], true);
                    if (!c_ks[li].buf || !c_kb[li].buf || !c_vs[li].buf || !c_vb[li].buf) return -11;
                } else {
                    c_ks[li] = c_kb[li] = c_vs[li] = c_vb[li] = {ws, 0, 0};
                }
            }
        }

        // Transient caller-owned I/O wrappers
        Q4ScopedDynRefs dyn_refs(acc.ctx);
        const size_t emb_chunk_bytes = (size_t)M * 2048u * 2u;
        LamqBufRef b_xemb[2] = {
            {ws, (NSUInteger)L.x_emb, (NSUInteger)emb_chunk_bytes},
            {ane2x, (NSUInteger)A.x_emb_c1, (NSUInteger)emb_chunk_bytes},
        };
        if (args->use_x_emb == 0u) {
            std::memcpy(ws_base + L.token_ids, args->token_ids, (size_t)M * sizeof(int32_t));
            std::memcpy(ane2x_base + A.tok_c1, args->token_ids + M, (size_t)M * sizeof(int32_t));
        } else if (args->x_emb_cpu != nullptr) {
            const uint8_t *xp = (const uint8_t *)args->x_emb_cpu;
            std::memcpy(ws_base + L.x_emb, xp, emb_chunk_bytes);
            std::memcpy(ane2x_base + A.x_emb_c1, xp + emb_chunk_bytes, emb_chunk_bytes);
        } else {
            LamqBufRef xf = dyn_refs.wrap(args->x_emb);
            if (!xf.buf) return -6;
            b_xemb[0] = {xf.buf, xf.offset, (NSUInteger)emb_chunk_bytes};
            b_xemb[1] = {xf.buf, xf.offset + (NSUInteger)emb_chunk_bytes, (NSUInteger)emb_chunk_bytes};
        }

        const bool l0_has_ple = (acc.layers[0].has_ple != 0);
        bool pending_async_ple = false;
        LamqBufRef b_ple[2] = {
            {ane2x, (NSUInteger)A.ple_emb_2x, (NSUInteger)emb_chunk_bytes},
            {ane2x, (NSUInteger)(A.ple_emb_2x + emb_chunk_bytes), (NSUInteger)emb_chunk_bytes},
        };
        if (acc.n_ple > 0u) {
            if (args->ple_fill_cb != nullptr) {
                if (l0_has_ple) {
                    if (args->ple_fill_cb(args->ple_fill_user, ane2x_base + A.ple_emb_2x) != 0) return -26;
                } else {
                    pending_async_ple = true;
                }
            } else if (args->ple_emb_cpu != nullptr) {
                std::memcpy(ane2x_base + A.ple_emb_2x, args->ple_emb_cpu, 2u * emb_chunk_bytes);
            } else if (args->ple_emb.ptr != 0u) {
                LamqBufRef pf = dyn_refs.wrap(args->ple_emb);
                if (!pf.buf) return -6;
                b_ple[0] = {pf.buf, pf.offset, (NSUInteger)emb_chunk_bytes};
                b_ple[1] = {pf.buf, pf.offset + (NSUInteger)emb_chunk_bytes, (NSUInteger)emb_chunk_bytes};
            } else {
                return -2;
            }
        }

        LamqBufRef b_logits{nil, 0, 0};
        if (args->compute_last_logits != 0u) {
            if (args->logits_out.ptr != 0u) {
                b_logits = dyn_refs.wrap(args->logits_out);
                if (!b_logits.buf) return -6;
            } else {
                b_logits = {acc.io_buf, (NSUInteger)acc.io_logits_off, (NSUInteger)((size_t)acc.vocab_size * 4u)};
            }
        }
        LamqBufRef b_wide = dyn_refs.wrap(args->wide_h_out);
        LamqBufRef b_finh = dyn_refs.wrap(args->final_h_out);
        LamqBufRef b_aux  = dyn_refs.wrap(args->aux_out);

        uint32_t aux_total_slots = 0u;
        std::vector<int32_t> aux_slot_for_layer(acc.n_layers, -1);
        int32_t aux_final_slot = -1;
        if (b_aux.buf != nil) {
            for (uint32_t li = 0u; li < acc.n_layers && li < 64u; ++li) {
                if ((args->aux_capture_mask >> li) & 1ULL) {
                    aux_slot_for_layer[li] = (int32_t)aux_total_slots++;
                }
            }
            if (args->aux_capture_final != 0u) {
                aux_final_slot = (int32_t)aux_total_slots++;
            }
        }
        const bool need_final_norm = (args->compute_last_logits != 0u) || (b_finh.buf != nil) || (args->aux_capture_final != 0u);
        const bool need_all_final = (b_finh.buf != nil) || (args->aux_capture_final != 0u);

        args->split_cold_misses_out = 0u;
        args->split_cold_bytes_out = 0u;

        // Ping-pong state buffers: [0]=Chunk 0, [1]=Chunk 1, [2]=Scratch destination (zero-copy pointer swap!)
        const NSUInteger wide_bytes = (NSUInteger)M * 8192u * 2u;
        const NSUInteger hin_bytes = (NSUInteger)M * 2048u * 2u;
        const NSUInteger inj_bytes = (NSUInteger)M * 4u * 2u;
        LamqBufRef wide_ref[3] = {
            {ws, (NSUInteger)L.h_a, wide_bytes},
            {ane2x, (NSUInteger)A.wide_c1, wide_bytes},
            {ane2x, (NSUInteger)A.wide_scratch, wide_bytes},
        };
        LamqBufRef h_in_ref[3] = {
            {ane2x, (NSUInteger)A.h_in_c0, hin_bytes},
            {ane2x, (NSUInteger)A.h_in_c1, hin_bytes},
            {ane2x, (NSUInteger)A.h_in_scratch, hin_bytes},
        };
        LamqBufRef hc_inj_ref[3] = {
            {ane2x, (NSUInteger)A.hc_inj_c0, inj_bytes},
            {ane2x, (NSUInteger)A.hc_inj_c1, inj_bytes},
            {ane2x, (NSUInteger)A.hc_inj_scratch, inj_bytes},
        };
        const LamqBufRef tok_ref[2] = {
            {ws, (NSUInteger)L.token_ids, (NSUInteger)M * 4u},
            {ane2x, (NSUInteger)A.tok_c1, (NSUInteger)M * 4u},
        };
        const LamqBufRef dummy{ws, 0, 0};

        // RAII cleanup guarantees no leaked ANE job handles on any error path.
        void *ane_job_c0 = nullptr;
        void *ane_job_c1 = nullptr;
        struct JobGuard {
            Q4AneContext *ane;
            void *&j0;
            void *&j1;
            uint64_t &sig;
            ~JobGuard() {
                if (j0) { q4_ane_internal_drain_job(ane, j0); j0 = nullptr; }
                if (j1) { q4_ane_internal_drain_job(ane, j1); j1 = nullptr; }
                q4_ane_internal_commit_gpu_sig(ane, sig);
            }
        } job_guard{ane, ane_job_c0, ane_job_c1, gpu_sig};

        auto signal_gpu_ready = [&]() -> uint64_t {
            const uint64_t v = ++gpu_sig;
            if (@available(macOS 26.0, *)) {
                [(id<MTL4CommandQueue>)acc.ctx->queue4_obj signalEvent:gpu_ready_ev value:v];
            }
            return v;
        };

        auto encode_aux_copy = [&](LamqMtl4Pass &pass, const LamqBufRef &src, uint32_t chunk_idx, int32_t aux_slot) {
            if (b_aux.buf == nil || aux_slot < 0) return;
            const NSUInteger chunk_off = (NSUInteger)chunk_idx * M * aux_total_slots * 2048u * 2u;
            LamqBufRef dst{b_aux.buf, b_aux.offset + chunk_off, (NSUInteger)M * aux_total_slots * 2048u * 2u};
            Q4Dims cfg{M, 2048u, aux_total_slots * 2048u, (uint32_t)aux_slot * 2048u};
            pass.set_pso(ps->p_copy_strided);
            pass.set_buf(0, src);
            pass.set_buf(1, dst);
            pass.set_bytes(2, &cfg, sizeof(cfg));
            pass.dispatch_tgs(MTLSizeMake(8, M, 1), MTLSizeMake(256, 1, 1));
        };

        auto encode_ple_on_wide = [&](LamqMtl4Pass &pass, uint32_t li, uint32_t chunk_idx, const LamqBufRef &wide_io) {
            const auto &bl = acc.layers[li];
            ps->encode_linear(pass, bl.ple_key_proj, M, b_ple[chunk_idx].buf, b_ple[chunk_idx].offset, ws, L.ple_k);
            ps->encode_linear(pass, bl.ple_val_proj, M, b_ple[chunk_idx].buf, b_ple[chunk_idx].offset, ws, L.ple_v);
            pass.barrier();
            {
                Q4Dims cfg{M, 0u, 0u, 0u};
                pass.set_pso(ps->p_ple_gate);
                pass.set_buf(0, ws, L.ple_k);
                pass.set_buf(1, wide_io);
                pass.set_buf(2, ws, L.ple_v);
                pass.set_buf(3, bl.ple_norm_key);
                pass.set_buf(4, bl.ple_norm_query);
                pass.set_buf(5, bl.ple_norm_conv);
                pass.set_buf(6, ws, L.ple_gv);
                pass.set_buf(7, ws, L.ple_gvn);
                pass.set_bytes(8, &cfg, sizeof(cfg));
                pass.dispatch_tgs(MTLSizeMake(M * 4u, 1, 1), MTLSizeMake(256, 1, 1));
                pass.barrier();
            }
            {
                Q4Dims cfg{M, 0u, 0u, 0u};
                pass.set_pso(ps->p_ple_conv_add);
                pass.set_buf(0, ws, L.ple_gv);
                pass.set_buf(1, ws, L.ple_gvn);
                pass.set_buf(2, bl.ple_conv_w);
                pass.set_buf(3, c_ple_conv[li]);
                pass.set_buf(4, wide_io);
                pass.set_bytes(5, &cfg, sizeof(cfg));
                pass.dispatch_tgs(MTLSizeMake(32, M, 1), MTLSizeMake(256, 1, 1));
                pass.barrier();
            }
            {
                Q4Dims cfg{M, 0u, 0u, 0u};
                pass.set_pso(ps->p_ple_conv_upd);
                pass.set_buf(0, ws, L.ple_gvn);
                pass.set_buf(1, c_ple_conv[li]);
                pass.set_bytes(2, &cfg, sizeof(cfg));
                pass.dispatch_tgs(MTLSizeMake(32, 1, 1), MTLSizeMake(256, 1, 1));
                pass.barrier();
            }
        };

        auto encode_quant_x = [&](LamqMtl4Pass &pass, const LamqBufRef &h_in_src, uint32_t slot) {
            Q4Dims qcfg{M, 2048u, ane_slots[slot].x_stride, 0u};
            pass.set_pso(ps->p_ane_quant_x);
            pass.set_buf(0, h_in_src);
            pass.set_buf(1, ane_slots[slot].x_buf, 0);
            pass.set_buf(2, ane_slots[slot].x_scale_buf, ane_slots[slot].x_scale_off);
            pass.set_bytes(3, &qcfg, sizeof(qcfg));
            pass.dispatch_tgs(MTLSizeMake(M, 1, 1), MTLSizeMake(128, 1, 1));
        };

        double total_gpu_ms = 0.0;
        const uint32_t start_pos = args->start_pos;

        // ====================================================================
        // Pre-loop: Embed Chunk 0 & Chunk 1 -> L0 PLE -> L0 Attn HC -> Quant X
        // ====================================================================
        uint64_t sig_x0 = 0u, sig_x1 = 0u;
        double c0_ane_t0 = 0.0, c1_ane_t0 = 0.0;
        {
            LamqMtl4Pass pass;
            if (!pass.begin(acc.ctx, !acc.use_serial)) return -12;
            const bool ane_active = !q4_ane_internal_is_retired(ane);

            for (uint32_t c = 0u; c < 2u; ++c) {
                if (c > 0u) pass.barrier();
                {
                    Q4Dims cfg{
                        M,
                        (args->use_x_emb == 0u && acc.has_gpu_embed) ? 1u : 0u,
                        (uint32_t)acc.has_gpu_rows,
                        l0_has_ple ? 0u : 1u
                    };
                    pass.set_pso(ps->p_embed_tile);
                    pass.set_buf(0, b_xemb[c]);
                    pass.set_buf(1, acc.has_gpu_embed ? acc.embed_dense : dummy);
                    pass.set_buf(2, acc.embed_rows.buf ? acc.embed_rows : dummy);
                    pass.set_buf(3, tok_ref[c]);
                    pass.set_buf(4, acc.layers[0].attn_hc.hc_norm);
                    pass.set_buf(5, wide_ref[c]);
                    pass.set_buf(6, ws, L.h_norm);
                    pass.set_bytes(7, &cfg, sizeof(cfg));
                    pass.dispatch_tgs(MTLSizeMake(M * 4u, 1, 1), MTLSizeMake(256, 1, 1));
                    pass.barrier();
                }
                if (l0_has_ple) {
                    encode_ple_on_wide(pass, 0u, c, wide_ref[c]);
                    Q4Dims cfg{M, 0u, 0u, 0u};
                    pass.set_pso(ps->p_hc_group_norm);
                    pass.set_buf(0, wide_ref[c]);
                    pass.set_buf(1, acc.layers[0].attn_hc.hc_norm);
                    pass.set_buf(2, ws, L.h_norm);
                    pass.set_bytes(3, &cfg, sizeof(cfg));
                    pass.dispatch_tgs(MTLSizeMake(M * 4u, 1, 1), MTLSizeMake(256, 1, 1));
                    pass.barrier();
                }
                ps->encode_hc_to(pass, acc.layers[0].attn_hc, M, ws, L.h_norm, h_in_ref[c], hc_inj_ref[c]);
                pass.barrier();
                encode_aux_copy(pass, h_in_ref[c], c, aux_slot_for_layer[0]);
                if (ane_active) {
                    encode_quant_x(pass, h_in_ref[c], c);
                }
            }

            if (pass.commit_async() != 0) return -20;
            sig_x0 = signal_gpu_ready();
            sig_x1 = sig_x0;
            if (ane_active) {
                ane_job_c0 = q4_ane_internal_launch_async(ane, 0u, 0u, M, sig_x0);
            }
            if (pending_async_ple) {
                if (args->ple_fill_cb(args->ple_fill_user, ane2x_base + A.ple_emb_2x) != 0) {
                    pass.wait();
                    return -26;
                }
                pending_async_ple = false;
            }
            if (pass.wait() != 0) return -20;
            total_gpu_ms += acc.ctx->last_gpu_ms;
            c0_ane_t0 = steady_ms();
        }

        // Helper encoding one full layer half-step (Chunk 0 or Chunk 1) into an open Metal 4 pass.
        auto encode_half_step = [&](LamqMtl4Pass &pass, uint32_t li, uint32_t c, bool use_ane, bool is_replay) {
            const auto &bl = acc.layers[li];
            const uint32_t pos_c = start_pos + c * M;
            const uint32_t end_pos_c = pos_c + M;
            const LamqBufRef &wide_cur = wide_ref[c];
            const LamqBufRef &wide_dst = wide_ref[2];
            const LamqBufRef &h_in_cur = h_in_ref[c];
            const LamqBufRef &h_in_dst = h_in_ref[2];
            const LamqBufRef &hc_inj_cur = hc_inj_ref[c];
            const LamqBufRef &hc_inj_dst = hc_inj_ref[2];

            // 0. Zero-corruption state backup (before ANE-fed step) or restore (on non-finite GPU replay)
            if (is_replay || use_ane) {
                auto blit_cache = [&](const LamqBufRef &cache_ref, size_t bk_off, size_t nbytes) {
                    if (is_replay) {
                        pass.copy_buf(ane2x, (NSUInteger)bk_off, cache_ref.buf, cache_ref.offset, (NSUInteger)nbytes);
                    } else {
                        pass.copy_buf(cache_ref.buf, cache_ref.offset, ane2x, (NSUInteger)bk_off, (NSUInteger)nbytes);
                    }
                };
                if (!bl.is_full_attn) {
                    blit_cache(c_gdn_conv[li], A.bk_gdn_conv, 3u * 8192u * 2u);
                    blit_cache(c_gdn_rec[li], A.bk_gdn_rec, 32u * 128u * 128u * 4u);
                } else {
                    const size_t qr_bytes = std::min<size_t>(c_qraw[li].length, qsa_raw_cap);
                    blit_cache(c_qraw[li], A.bk_qsa_raw, qr_bytes);
                }
                if (li + 1u < acc.n_layers && acc.layers[li + 1u].has_ple) {
                    blit_cache(c_ple_conv[li + 1u], A.bk_ple_conv, 9u * 8192u * 2u);
                }
                pass.barrier_blit_to_dispatch();
            }

            // 1. Attention Block: ANE unpack+scale+transpose OR pure GPU NAX GEMM
            if (!bl.is_full_attn) {
                // Keep tiny [M, 64] ab projection strictly on GPU!
                ps->encode_bf16_raw(pass, bl.gdn_in_proj_ab, M, 64u, 2048u, h_in_cur.buf, h_in_cur.offset, ws, L.ab);
                if (use_ane) {
                    uint32_t umeta[5] = {M, bl.gdn_qkvz.M, 0u, M, (fault_mode == 3u) ? 1u : 0u};
                    pass.set_pso(ps->p_ane_unpack_tr);
                    pass.set_buf(0, ane_slots[c].y_buf, 0);
                    pass.set_buf(1, w_scales_buf, (NSUInteger)w_scale_offs[li] * sizeof(float));
                    pass.set_buf(2, ane_slots[c].x_scale_buf, ane_slots[c].x_scale_off);
                    pass.set_buf(3, ws, L.qkvz);
                    pass.set_buf(4, ws, L.qkvz);
                    pass.set_buf(5, ane_slots[c].status_buf, 0);
                    pass.set_bytes(6, umeta, sizeof(umeta));
                    pass.dispatch_tgs(MTLSizeMake((bl.gdn_qkvz.M + 31u) / 32u, (M + 31u) / 32u, 1), MTLSizeMake(32, 8, 1));
                } else {
                    ps->encode_linear(pass, bl.gdn_qkvz, M, h_in_cur.buf, h_in_cur.offset, ws, L.qkvz);
                }
                pass.barrier();

                // Batched GDN pre-conv + SiLU + Q/K L2 norm
                {
                    Q4Dims cfg{M, bl.gdn_qkvz.M, 0u, 0u};
                    pass.set_pso(ps->p_gdn_pre);
                    pass.set_buf(0, ws, L.qkvz);
                    pass.set_buf(1, c_gdn_conv[li]);
                    pass.set_buf(2, bl.gdn_conv_w);
                    pass.set_buf(3, ws, L.x_gdn);
                    pass.set_bytes(4, &cfg, sizeof(cfg));
                    pass.dispatch_tgs(MTLSizeMake(64, M, 1), MTLSizeMake(128, 1, 1));
                    pass.barrier();
                }
                {
                    Q4Dims cfg{M, bl.gdn_qkvz.M, 0u, 0u};
                    pass.set_pso(ps->p_gdn_conv_upd);
                    pass.set_buf(0, ws, L.qkvz);
                    pass.set_buf(1, c_gdn_conv[li]);
                    pass.set_bytes(2, &cfg, sizeof(cfg));
                    pass.dispatch_tgs(MTLSizeMake(32, 1, 1), MTLSizeMake(256, 1, 1));
                }

                // Chunkwise WY NAX GDN recurrence updating c_gdn_rec[li] in-place!
                {
                    const uint32_t nc = (M + 31u) >> 5u;
                    Q4Dims cfg{M, 0u, 0u, 0u};
                    pass.set_pso(ps->p_gdn_s1);
                    pass.set_buf(0, ws, L.x_gdn);
                    pass.set_buf(1, ws, L.ab);
                    pass.set_buf(2, bl.gdn_A_exp_neg);
                    pass.set_buf(3, bl.gdn_dt_bias);
                    pass.set_buf(4, ws, L.gdn_T_h);
                    pass.set_buf(5, ws, L.gdn_AQK_h);
                    pass.set_buf(6, ws, L.gdn_fac);
                    pass.set_buf(7, ws, L.gdn_K_h);
                    pass.set_buf(8, ws, L.gdn_Q_h);
                    pass.set_bytes(9, &cfg, sizeof(cfg));
                    pass.dispatch_tgs(MTLSizeMake(nc, 32, 1), MTLSizeMake(128, 1, 1));
                    pass.barrier();

                    pass.set_pso(ps->p_gdn_s2);
                    pass.set_buf(0, ws, L.x_gdn);
                    pass.set_buf(1, ws, L.gdn_T_h);
                    pass.set_buf(2, ws, L.gdn_AQK_h);
                    pass.set_buf(3, ws, L.gdn_fac);
                    pass.set_buf(4, ws, L.gdn_K_h);
                    pass.set_buf(5, ws, L.gdn_Q_h);
                    pass.set_buf(6, c_gdn_rec[li]);
                    pass.set_buf(7, ws, L.y_gdn);
                    pass.set_bytes(8, &cfg, sizeof(cfg));
                    pass.dispatch_tgs(MTLSizeMake(128, 1, 1), MTLSizeMake(128, 1, 1));
                    pass.barrier();
                }

                // GDN post RMSNorm + gate + out_proj (strictly on GPU)
                {
                    Q4Dims cfg{M, bl.gdn_qkvz.M, 8192u, (uint32_t)bl.gdn_gate_sigmoid};
                    pass.set_pso(ps->p_gdn_post);
                    pass.set_buf(0, ws, L.y_gdn);
                    pass.set_buf(1, ws, L.qkvz);
                    pass.set_buf(2, bl.gdn_norm_w);
                    pass.set_buf(3, ws, L.core);
                    pass.set_bytes(4, &cfg, sizeof(cfg));
                    pass.dispatch_tgs(MTLSizeMake(M * 32u, 1, 1), MTLSizeMake(128, 1, 1));
                    pass.barrier();
                }
                ps->encode_linear(pass, bl.gdn_out_proj, M, ws, L.core, ws, L.a_out);
                pass.barrier();
            } else {
                const uint32_t kv_m = (bl.qsa_kv_idx_lin.kind != Q4_LIN_NONE) ? bl.qsa_kv_idx_lin.M : 1664u;
                if (use_ane) {
                    uint32_t umeta[5] = {M, bl.qsa_q_proj.M, kv_m, M, (fault_mode == 3u) ? 1u : 0u};
                    pass.set_pso(ps->p_ane_unpack_tr);
                    pass.set_buf(0, ane_slots[c].y_buf, 0);
                    pass.set_buf(1, w_scales_buf, (NSUInteger)w_scale_offs[li] * sizeof(float));
                    pass.set_buf(2, ane_slots[c].x_scale_buf, ane_slots[c].x_scale_off);
                    pass.set_buf(3, ws, L.q_raw);
                    pass.set_buf(4, ws, L.kv_idx);
                    pass.set_buf(5, ane_slots[c].status_buf, 0);
                    pass.set_bytes(6, umeta, sizeof(umeta));
                    pass.dispatch_tgs(
                        MTLSizeMake((bl.qsa_q_proj.M + kv_m + 31u) / 32u, (M + 31u) / 32u, 1),
                        MTLSizeMake(32, 8, 1)
                    );
                } else {
                    if (bl.qsa_kv_idx_lin.kind != Q4_LIN_NONE) {
                        ps->encode_linear(pass, bl.qsa_kv_idx_lin, M, h_in_cur.buf, h_in_cur.offset, ws, L.kv_idx);
                    } else {
                        ps->encode_bf16_raw(pass, bl.qsa_kv_idx_w, M, 1664u, 2048u, h_in_cur.buf, h_in_cur.offset, ws, L.kv_idx);
                    }
                    ps->encode_linear(pass, bl.qsa_q_proj, M, h_in_cur.buf, h_in_cur.offset, ws, L.q_raw);
                }
                pass.barrier();

                // Prep Q/Gate, KV Quant+Store, Prep IQ, Update IK (4-way concurrent)
                {
                    uint32_t q_meta[5] = {M, pos_c, 0u, 0u, 0u};
                    pass.set_pso(ps->p_qsa_prep_q);
                    pass.set_buf(0, ws, L.q_raw);
                    pass.set_buf(1, bl.qsa_q_norm);
                    pass.set_buf(2, b_cos);
                    pass.set_buf(3, b_sin);
                    pass.set_buf(4, ws, L.q_rot);
                    pass.set_buf(5, ws, L.gate);
                    pass.set_bytes(6, q_meta, sizeof(q_meta));
                    pass.dispatch_tgs(MTLSizeMake(M * 16u, 1, 1), MTLSizeMake(256, 1, 1));
                }
                {
                    uint32_t kv_meta[7] = {M, pos_c, pos_c, cache->cap, 0u, 0u, 0u};
                    pass.set_pso(ps->p_qsa_kv_store[kv_idx_mode]);
                    pass.set_buf(0, ws, L.kv_idx);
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
                    pass.dispatch_tgs(MTLSizeMake(M * 2u, 1, 1), MTLSizeMake(256, 1, 1));
                }
                {
                    uint32_t iq_meta[5] = {M, pos_c, 0u, 0u, 0u};
                    pass.set_pso(ps->p_qsa_prep_iq);
                    pass.set_buf(0, ws, L.kv_idx);
                    pass.set_buf(1, bl.qsa_idx_q_norm);
                    pass.set_buf(2, b_cos);
                    pass.set_buf(3, b_sin);
                    pass.set_buf(4, ws, L.iq_rot);
                    pass.set_bytes(5, iq_meta, sizeof(iq_meta));
                    pass.dispatch_tgs(MTLSizeMake(M * 4u, 1, 1), MTLSizeMake(128, 1, 1));
                }
                {
                    uint32_t ik_meta[6] = {M, pos_c, cache->raw_ring, 0u, 0u, 128u};
                    q4_internal_invalidate_qsa_key(eng, bl.qsa_slot, pos_c);
                    pass.set_pso(ps->p_qsa_update_ik);
                    pass.set_buf(0, ws, L.kv_idx);
                    pass.set_buf(1, bl.qsa_idx_k_norm);
                    pass.set_buf(2, b_cos);
                    pass.set_buf(3, b_sin);
                    pass.set_buf(4, c_qraw[li]);
                    pass.set_buf(5, c_qcmp[li]);
                    pass.set_buf(6, dummy);
                    pass.set_buf(7, dummy);
                    pass.set_bytes(8, ik_meta, sizeof(ik_meta));
                    pass.dispatch_tgs(MTLSizeMake(1, 1, 1), MTLSizeMake(128, 1, 1));
                }
                pass.barrier();

                const uint32_t n_groups = end_pos_c / acc.indexer_gs;
                const bool is_sparse = (end_pos_c > acc.indexer_budget) && (n_groups > 0u);
                const uint32_t keep = std::min<uint32_t>(acc.indexer_budget / acc.indexer_gs, n_groups);
                const uint32_t n_pairs = (M + 1u) >> 1u;

                if (is_sparse) {
                    const uint32_t max_rows_per_tile = std::max<uint32_t>(
                        1u, (uint32_t)(kQsaScoresCapBytes / ((size_t)n_groups * 4u))
                    );
                    const uint32_t score_tile = std::min<uint32_t>(M, max_rows_per_tile);
                    const bool use_top512 = (keep == 512u && n_groups > 512u && n_groups <= 131072u &&
                                             ps->p_qsa_top512.maxTotalThreadsPerThreadgroup >= 512u);
                    const bool write_peaks = use_top512 && (n_groups > 8192u);

                    for (uint32_t t_sub = 0u; t_sub < M; t_sub += score_tile) {
                        const uint32_t n_sub = std::min<uint32_t>(score_tile, M - t_sub);
                        {
                            Q4Dims scfg{n_sub, pos_c + t_sub, n_groups, write_peaks ? 1u : 0u};
                            pass.set_pso(ps->p_qsa_score_nax);
                            pass.set_buf(0, ws, L.iq_rot + (NSUInteger)t_sub * 4u * 128u * 2u);
                            pass.set_buf(1, c_qcmp[li]);
                            pass.set_buf(2, ws, L.qsa_scores);
                            pass.set_buf(3, ws, L.qsa_peaks);
                            pass.set_bytes(4, &scfg, sizeof(scfg));
                            pass.dispatch_tgs(
                                MTLSizeMake((n_groups + 63u) / 64u, (n_sub + 63u) / 64u, 1),
                                MTLSizeMake(128, 1, 1)
                            );
                            pass.barrier();
                        }
                        {
                            const NSUInteger gid_off = L.group_ids + (NSUInteger)t_sub * keep * 4u;
                            Q4Dims kcfg{n_sub, n_groups, keep, 0u};
                            if (use_top512) {
                                pass.set_pso(ps->p_qsa_top512);
                                pass.set_buf(0, ws, L.qsa_scores);
                                pass.set_buf(1, ws, L.qsa_peaks);
                                pass.set_buf(2, ws, gid_off);
                                pass.set_bytes(3, &kcfg, sizeof(kcfg));
                                pass.dispatch_tgs(MTLSizeMake(n_sub, 1, 1), MTLSizeMake(512, 1, 1));
                            } else {
                                pass.set_pso(ps->p_qsa_topk);
                                pass.set_buf(0, ws, L.qsa_scores);
                                pass.set_buf(1, ws, gid_off);
                                pass.set_bytes(2, &kcfg, sizeof(kcfg));
                                pass.dispatch_tgs(MTLSizeMake(n_sub, 1, 1), MTLSizeMake(256, 1, 1));
                            }
                            pass.barrier();
                        }
                    }

                    {
                        uint32_t umeta[4] = {M, pos_c, keep, 1024u};
                        pass.set_pso(ps->p_qsa_union_bq2);
                        pass.set_buf(0, ws, L.group_ids);
                        pass.set_buf(1, ws, L.u_packed);
                        pass.set_buf(2, ws, L.u_counts);
                        pass.set_bytes(3, umeta, sizeof(umeta));
                        pass.dispatch_tgs(MTLSizeMake(n_pairs, 1, 1), MTLSizeMake(256, 1, 1));
                        pass.barrier();
                    }
                }

                {
                    uint32_t smeta[4] = {M, pos_c, cache->cap, 1024u};
                    pass.set_pso(is_sparse ? ps->p_qsa_sparse_sdpa[kv_idx_mode] : ps->p_qsa_dense_sdpa[kv_idx_mode]);
                    pass.set_buf(0, ws, L.q_rot);
                    pass.set_buf(1, c_kc[li]);
                    pass.set_buf(2, c_ks[li]);
                    pass.set_buf(3, c_kb[li]);
                    pass.set_buf(4, c_vc[li]);
                    pass.set_buf(5, c_vs[li]);
                    pass.set_buf(6, c_vb[li]);
                    pass.set_buf(7, ws, L.u_packed);
                    pass.set_buf(8, ws, L.u_counts);
                    pass.set_buf(9, ws, L.gate);
                    pass.set_buf(10, ws, L.attn_gated);
                    pass.set_bytes(11, smeta, sizeof(smeta));
                    pass.dispatch_tgs(MTLSizeMake(1, n_pairs, 2), MTLSizeMake(128, 1, 1));
                    pass.barrier();
                }

                ps->encode_linear(pass, bl.qsa_o_proj, M, ws, L.attn_gated, ws, L.a_out);
                pass.barrier();
            }

            // 2. Post-Attention HC Combine + Fused MLP hc_norm -> ws[L.h_b], ws[L.h_norm]
            {
                Q4Dims cfg{M, 1u, 0u, 0u};
                pass.set_pso(ps->p_hc_combine_norm);
                pass.set_buf(0, wide_cur);
                pass.set_buf(1, ws, L.a_out);
                pass.set_buf(2, hc_inj_cur);
                pass.set_buf(3, bl.mlp_hc.hc_norm);
                pass.set_buf(4, ws, L.h_b);
                pass.set_buf(5, ws, L.h_norm);
                pass.set_bytes(6, &cfg, sizeof(cfg));
                pass.dispatch_tgs(MTLSizeMake(M * 4u, 1, 1), MTLSizeMake(256, 1, 1));
                pass.barrier();
            }

            // 3. MLP HC Mixer -> ws[L.h_in], ws[L.hc_inj]
            ps->encode_hc(pass, bl.mlp_hc, M, ws, L.h_norm, L.h_in, L.hc_inj);
            pass.barrier();

            // 4. Shared Expert + Routed Packed 256-Expert MoE (strictly on GPU!)
            ps->encode_linear(pass, bl.sh_gu, M, ws, L.h_in, ws, L.sh_gu);
            ps->encode_bf16_raw(pass, bl.sh_gate_w, M, 1u, 2048u, ws, L.h_in, ws, L.sh_gate);
            ps->encode_router(pass, bl.router_w, bl.router_w_bf16 != 0, M, ws, L.h_in, ws, L.r_logits);
            {
                pass.set_pso(ps->p_rht2048);
                pass.set_buf(0, ws, L.h_in);
                pass.set_buf(1, bl.gu_s_in);
                pass.set_buf(2, ws, L.xr_gu);
                pass.dispatch_tgs(MTLSizeMake(M, 1, 1), MTLSizeMake(256, 1, 1));
            }
            pass.barrier();

            {
                Q4Dims cfg{M, 0u, 0u, 0u};
                pass.set_pso(ps->p_sh_swiglu);
                pass.set_buf(0, ws, L.sh_gu);
                pass.set_buf(1, ws, L.sh_mid);
                pass.set_bytes(2, &cfg, sizeof(cfg));
                pass.dispatch_tgs(MTLSizeMake(M * 2u, 1, 1), MTLSizeMake(256, 1, 1));
            }
            {
                pass.set_pso(ps->p_router_top8);
                pass.set_buf(0, ws, L.r_logits);
                pass.set_buf(1, ws, L.r_eids);
                pass.set_buf(2, ws, L.r_topw);
                pass.dispatch_tgs(MTLSizeMake(M, 1, 1), MTLSizeMake(256, 1, 1));
            }
            pass.barrier();

            ps->encode_linear(pass, bl.sh_dn, M, ws, L.sh_mid, ws, L.sh_dn);
            {
                const uint32_t n_slots = M * 8u;
                {
                    Q4Dims scfg{n_slots, 32u, 0u, 0u};
                    pass.set_pso(ps->p_moe_sort_plan);
                    pass.set_buf(0, ws, L.r_eids);
                    pass.set_buf(1, bl.gu_side.exp_fid);
                    pass.set_buf(2, bl.dn_side.exp_fid);
                    pass.set_buf(3, ws, L.moe_slot_order);
                    pass.set_buf(4, ws, L.moe_sorted_eids);
                    pass.set_buf(5, ws, L.moe_gu_units);
                    pass.set_buf(6, ws, L.moe_dn_units);
                    pass.set_buf(7, ws, L.moe_indirect);
                    pass.set_bytes(8, &scfg, sizeof(scfg));
                    pass.dispatch_tgs(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
                    pass.barrier();
                }
                if (bl.gu_side.f456_mask != 0u) {
                    pass.set_pso(ps->p_moe_f456_gu);
                    pass.set_buf(0, ws, L.xr_gu);
                    pass.set_buf(1, bl.gu_side.codes);
                    pass.set_buf(2, bl.gu_side.scales);
                    pass.set_buf(3, bl.gu_side.exp_code_off);
                    pass.set_buf(4, bl.gu_side.exp_scale_off);
                    pass.set_buf(5, bl.gu_side.luts[4].buf ? bl.gu_side.luts[4] : dummy);
                    pass.set_buf(6, bl.gu_side.luts[5].buf ? bl.gu_side.luts[5] : dummy);
                    pass.set_buf(7, bl.gu_side.luts[6].buf ? bl.gu_side.luts[6] : dummy);
                    pass.set_buf(8, ws, L.moe_gu_units);
                    pass.set_buf(9, ws, L.moe_slot_order);
                    pass.set_buf(10, ws, L.gu_out);
                    pass.dispatch_indirect(ws, L.moe_indirect, MTLSizeMake(128, 1, 1));
                } else {
                    pass.set_pso(ps->p_moe_per_gu);
                    pass.set_buf(0, ws, L.xr_gu);
                    pass.set_buf(1, bl.gu_side.codes);
                    pass.set_buf(2, bl.gu_side.scales);
                    pass.set_buf(3, bl.gu_side.exp_code_off);
                    pass.set_buf(4, bl.gu_side.exp_scale_off);
                    pass.set_buf(5, bl.gu_side.luts[6]);
                    pass.set_buf(6, ws, L.moe_gu_units);
                    pass.set_buf(7, ws, L.moe_slot_order);
                    pass.set_buf(8, ws, L.gu_out);
                    pass.dispatch_indirect(ws, L.moe_indirect, MTLSizeMake(128, 1, 1));
                }
                pass.barrier();
                {
                    pass.set_pso(ps->p_swiglu_rht512);
                    pass.set_buf(0, ws, L.gu_out);
                    pass.set_buf(1, bl.dn_s_in_all);
                    pass.set_buf(2, ws, L.moe_sorted_eids);
                    pass.set_buf(3, ws, L.xr_dn);
                    pass.dispatch_tgs(MTLSizeMake(n_slots, 1, 1), MTLSizeMake(256, 1, 1));
                    pass.barrier();
                }
                if (bl.dn_side.f456_mask != 0u) {
                    pass.set_pso(ps->p_moe_f456_dn);
                    pass.set_buf(0, ws, L.xr_dn);
                    pass.set_buf(1, bl.dn_side.codes);
                    pass.set_buf(2, bl.dn_side.scales);
                    pass.set_buf(3, bl.dn_side.exp_code_off);
                    pass.set_buf(4, bl.dn_side.exp_scale_off);
                    pass.set_buf(5, bl.dn_side.luts[4].buf ? bl.dn_side.luts[4] : dummy);
                    pass.set_buf(6, bl.dn_side.luts[5].buf ? bl.dn_side.luts[5] : dummy);
                    pass.set_buf(7, bl.dn_side.luts[6].buf ? bl.dn_side.luts[6] : dummy);
                    pass.set_buf(8, ws, L.moe_dn_units);
                    pass.set_buf(9, ws, L.moe_slot_order);
                    pass.set_buf(10, ws, L.dn_out);
                    pass.dispatch_indirect(ws, L.moe_indirect + 16u, MTLSizeMake(128, 1, 1));
                } else {
                    pass.set_pso(ps->p_moe_per_dn);
                    pass.set_buf(0, ws, L.xr_dn);
                    pass.set_buf(1, bl.dn_side.codes);
                    pass.set_buf(2, bl.dn_side.scales);
                    pass.set_buf(3, bl.dn_side.exp_code_off);
                    pass.set_buf(4, bl.dn_side.exp_scale_off);
                    pass.set_buf(5, bl.dn_side.luts[6]);
                    pass.set_buf(6, ws, L.moe_dn_units);
                    pass.set_buf(7, ws, L.moe_slot_order);
                    pass.set_buf(8, ws, L.dn_out);
                    pass.dispatch_indirect(ws, L.moe_indirect + 16u, MTLSizeMake(128, 1, 1));
                }
                pass.barrier();
            }

            // 5. Post-MLP HC Combine + Next hc_norm -> wide_dst
            LamqBufRef nxt_norm = dummy;
            bool do_nxt_norm = false;
            if (li + 1u < acc.n_layers) {
                if (!acc.layers[li + 1u].has_ple) {
                    nxt_norm = acc.layers[li + 1u].attn_hc.hc_norm;
                    do_nxt_norm = true;
                }
            } else if ((c == 1u && need_final_norm) || (c == 0u && need_all_final)) {
                nxt_norm = acc.final_mixer->hc_norm;
                do_nxt_norm = true;
            }
            {
                Q4Dims cfg{M, do_nxt_norm ? 1u : 0u, 0u, 0u};
                pass.set_pso(ps->p_moe_reduce_hc_shared);
                pass.set_buf(0, ws, L.dn_out);
                pass.set_buf(1, ws, L.r_topw);
                pass.set_buf(2, ws, L.sh_dn);
                pass.set_buf(3, ws, L.sh_gate);
                pass.set_buf(4, ws, L.h_b);
                pass.set_buf(5, ws, L.hc_inj);
                pass.set_buf(6, nxt_norm);
                pass.set_buf(7, wide_dst);
                pass.set_buf(8, ws, L.h_norm);
                pass.set_bytes(9, &cfg, sizeof(cfg));
                pass.dispatch_tgs(MTLSizeMake(M, 1, 1), MTLSizeMake(256, 1, 1));
                pass.barrier();
            }

            // 6. Prepare Layer li + 1 inputs (or Chunk 0 fused final_mixer on the last layer)
            if (li + 1u < acc.n_layers) {
                const auto &nxt = acc.layers[li + 1u];
                if (nxt.has_ple) {
                    encode_ple_on_wide(pass, li + 1u, c, wide_dst);
                    Q4Dims cfg{M, 0u, 0u, 0u};
                    pass.set_pso(ps->p_hc_group_norm);
                    pass.set_buf(0, wide_dst);
                    pass.set_buf(1, nxt.attn_hc.hc_norm);
                    pass.set_buf(2, ws, L.h_norm);
                    pass.set_bytes(3, &cfg, sizeof(cfg));
                    pass.dispatch_tgs(MTLSizeMake(M * 4u, 1, 1), MTLSizeMake(256, 1, 1));
                    pass.barrier();
                }
                ps->encode_hc_to(pass, nxt.attn_hc, M, ws, L.h_norm, h_in_dst, hc_inj_dst);
                pass.barrier();
                encode_aux_copy(pass, h_in_dst, c, aux_slot_for_layer[li + 1u]);
                if (!is_replay && !q4_ane_internal_is_retired(ane)) {
                    encode_quant_x(pass, h_in_dst, c);
                }
            } else if (c == 0u && need_all_final) {
                // Consume fused FP32 final norm directly (matches q4_engine_prefill_chunk bit-for-bit!).
                ps->encode_hc(pass, *acc.final_mixer, M, ws, L.h_norm, L.a_out, L.hc_inj);
                pass.barrier();
                if (b_finh.buf != nil) {
                    LamqBufRef dst{b_finh.buf, b_finh.offset, hin_bytes};
                    Q4Dims cfg{M, 2048u, 2048u, 0u};
                    pass.set_pso(ps->p_copy_strided);
                    pass.set_buf(0, ws, L.a_out);
                    pass.set_buf(1, dst);
                    pass.set_bytes(2, &cfg, sizeof(cfg));
                    pass.dispatch_tgs(MTLSizeMake(8, M, 1), MTLSizeMake(256, 1, 1));
                }
                encode_aux_copy(pass, LamqBufRef{ws, (NSUInteger)L.a_out, hin_bytes}, 0u, aux_final_slot);
            }
        };

        // ====================================================================
        // Causal 2-Chunk Half-Layer Stagger Main Loop
        // ====================================================================
        for (uint32_t li = 0u; li < acc.n_layers; ++li) {
            // --- Half-step A: Join ANE(l, C0) -> Launch ANE(l, C1) -> Run GPU(l, C0) ---
            bool c0_use_ane = false;
            if (ane_job_c0 != nullptr) {
                c0_use_ane = q4_ane_internal_wait_job(ane, ane_job_c0, c0_ane_t0);
                ane_job_c0 = nullptr;
            }
            if (!q4_ane_internal_is_retired(ane)) {
                c1_ane_t0 = steady_ms();
                ane_job_c1 = q4_ane_internal_launch_async(ane, li, 1u, M, sig_x1);
            }
            {
                if (c0_use_ane) *status_ptr = 0u;
                LamqMtl4Pass pass;
                if (!pass.begin(acc.ctx, !acc.use_serial)) return -12;
                encode_half_step(pass, li, 0u, c0_use_ane, false);
                if (pass.commit_async() != 0) return -20;
                sig_x0 = signal_gpu_ready();
                if (pass.wait() != 0) return -20;
                total_gpu_ms += acc.ctx->last_gpu_ms;
            }
            if (c0_use_ane && *status_ptr != 0u) {
                if (ane_job_c1) { q4_ane_internal_drain_job(ane, ane_job_c1); ane_job_c1 = nullptr; }
                q4_ane_internal_report_nonfinite(ane);
                LamqMtl4Pass replay;
                if (!replay.begin(acc.ctx, !acc.use_serial)) return -12;
                encode_half_step(replay, li, 0u, false, true);
                if (replay.commit_and_wait() != 0) return -20;
                total_gpu_ms += acc.ctx->last_gpu_ms;
            } else if (c0_use_ane) {
                q4_ane_internal_record_served(ane);
            }
            std::swap(wide_ref[0], wide_ref[2]);
            std::swap(h_in_ref[0], h_in_ref[2]);
            std::swap(hc_inj_ref[0], hc_inj_ref[2]);

            // --- Half-step B: Join ANE(l, C1) -> Launch ANE(l+1, C0) -> Run GPU(l, C1) ---
            bool c1_use_ane = false;
            if (ane_job_c1 != nullptr) {
                c1_use_ane = q4_ane_internal_wait_job(ane, ane_job_c1, c1_ane_t0);
                ane_job_c1 = nullptr;
            }
            if (li + 1u < acc.n_layers && !q4_ane_internal_is_retired(ane)) {
                c0_ane_t0 = steady_ms();
                ane_job_c0 = q4_ane_internal_launch_async(ane, li + 1u, 0u, M, sig_x0);
            }
            {
                if (c1_use_ane) *status_ptr = 0u;
                LamqMtl4Pass pass;
                if (!pass.begin(acc.ctx, !acc.use_serial)) return -12;
                encode_half_step(pass, li, 1u, c1_use_ane, false);
                if (pass.commit_async() != 0) return -20;
                sig_x1 = signal_gpu_ready();
                if (pass.wait() != 0) return -20;
                total_gpu_ms += acc.ctx->last_gpu_ms;
            }
            if (c1_use_ane && *status_ptr != 0u) {
                if (ane_job_c0) { q4_ane_internal_drain_job(ane, ane_job_c0); ane_job_c0 = nullptr; }
                q4_ane_internal_report_nonfinite(ane);
                LamqMtl4Pass replay;
                if (!replay.begin(acc.ctx, !acc.use_serial)) return -12;
                encode_half_step(replay, li, 1u, false, true);
                if (replay.commit_and_wait() != 0) return -20;
                total_gpu_ms += acc.ctx->last_gpu_ms;
            } else if (c1_use_ane) {
                q4_ane_internal_record_served(ane);
            }
            std::swap(wide_ref[1], wide_ref[2]);
            std::swap(h_in_ref[1], h_in_ref[2]);
            std::swap(hc_inj_ref[1], hc_inj_ref[2]);
        }

        // ====================================================================
        // Post-loop: Capture wide_h_out, final_h_out, aux_capture_final, Last Logits
        // ====================================================================
        if (b_wide.buf != nil || need_final_norm) {
            LamqMtl4Pass pass;
            if (!pass.begin(acc.ctx, !acc.use_serial)) return -12;

            if (b_wide.buf != nil) {
                for (uint32_t c = 0u; c < 2u; ++c) {
                    LamqBufRef dst{b_wide.buf, b_wide.offset + (NSUInteger)c * wide_bytes, wide_bytes};
                    Q4Dims cfg{M, 8192u, 8192u, 0u};
                    pass.set_pso(ps->p_copy_strided);
                    pass.set_buf(0, wide_ref[c]);
                    pass.set_buf(1, dst);
                    pass.set_bytes(2, &cfg, sizeof(cfg));
                    pass.dispatch_tgs(MTLSizeMake(32, M, 1), MTLSizeMake(256, 1, 1));
                }
            }

            if (need_final_norm) {
                // ws[L.h_norm] already holds Chunk 1's fused FP32 final_mixer norm from Layer N-1 Half-step B!
                // Chunk 0's final_mixer (when need_all_final) already ran fused at the end of Layer N-1 Half-step A!
                if (need_all_final) {
                    ps->encode_hc(pass, *acc.final_mixer, M, ws, L.h_norm, L.a_out, L.hc_inj);
                    pass.barrier();
                    if (b_finh.buf != nil) {
                        LamqBufRef dst{b_finh.buf, b_finh.offset + hin_bytes, hin_bytes};
                        Q4Dims cfg{M, 2048u, 2048u, 0u};
                        pass.set_pso(ps->p_copy_strided);
                        pass.set_buf(0, ws, L.a_out);
                        pass.set_buf(1, dst);
                        pass.set_bytes(2, &cfg, sizeof(cfg));
                        pass.dispatch_tgs(MTLSizeMake(8, M, 1), MTLSizeMake(256, 1, 1));
                    }
                    encode_aux_copy(pass, LamqBufRef{ws, (NSUInteger)L.a_out, hin_bytes}, 1u, aux_final_slot);
                    if (args->compute_last_logits != 0u && b_logits.buf != nil) {
                        const NSUInteger last_hf_off = L.a_out + (NSUInteger)(M - 1u) * 2048u * 2u;
                        int lrc = q4_internal_encode_last_logits(eng, pass, ws, last_hf_off, b_logits);
                        if (lrc != 0) { pass.discard(); return lrc; }
                    }
                } else if (args->compute_last_logits != 0u && b_logits.buf != nil) {
                    const NSUInteger last_norm_off = L.h_norm + (NSUInteger)(M - 1u) * 8192u * 2u;
                    ps->encode_hc(pass, *acc.final_mixer, 1u, ws, last_norm_off, L.a_out, L.hc_inj);
                    pass.barrier();
                    int lrc = q4_internal_encode_last_logits(eng, pass, ws, L.a_out, b_logits);
                    if (lrc != 0) { pass.discard(); return lrc; }
                }
            }

            if (pass.commit_and_wait() != 0) return -20;
            total_gpu_ms += acc.ctx->last_gpu_ms;
        }

        acc.ctx->last_gpu_ms = total_gpu_ms;
        q4_ane_internal_finish_2x(ane, steady_ms() - t_total_start, total_gpu_ms);
        return 0;
    }
}

int q4_engine_mtp_prefill_kv(
    Q4NativeEngine *eng,
    const Q4MTPCacheDesc *cache,
    uint32_t T,
    uint32_t start_pos,
    int32_t rope_delta,
    uint32_t use_gpu_tok,
    const int32_t *token_ids,
    const void *tok_emb_cpu,
    LamqPtrView h_wide_view
) {
    if (!eng || !cache || T == 0u || T > 2u * kMaxPackedPrefillT || h_wide_view.ptr == 0u) return -1;
    if (T > kMaxPackedPrefillT) {
        for (uint32_t off = 0u; off < T; off += kMaxPackedPrefillT) {
            const uint32_t sub = std::min<uint32_t>(kMaxPackedPrefillT, T - off);
            const int32_t *sub_ids = token_ids ? (token_ids + off) : nullptr;
            const void *sub_emb = tok_emb_cpu
                ? ((const uint8_t *)tok_emb_cpu + (size_t)off * 2048u * 2u) : nullptr;
            const uint64_t row_bytes = 8192ULL * 2ULL;
            LamqPtrView sub_hw{h_wide_view.ptr + (uint64_t)off * row_bytes, (uint64_t)sub * row_bytes};
            const int rc = q4_engine_mtp_prefill_kv(
                eng, cache, sub, start_pos + off, rope_delta, use_gpu_tok, sub_ids, sub_emb, sub_hw);
            if (rc != 0) return rc;
        }
        return 0;
    }
    Q4PrefillAccess acc;
    if (!q4_internal_get_prefill_access(eng, acc)) return -1;
    if (!acc.mtp || !acc.mtp->bound || !acc.ctx->supports_metal4) return -2;
    const int kv_idx_mode = (cache->kv_bits == 0u) ? 0 : (cache->kv_bits == 8u ? 1 : (cache->kv_bits == 4u ? 2 : -1));
    if (kv_idx_mode < 0 || start_pos + T > cache->cap) return -3;

    @autoreleasepool {
        if (!*acc.prefill_slot) *acc.prefill_slot = new Q4PrefillState();
        Q4PrefillState *ps = *acc.prefill_slot;
        if (!ps->cache_psos(acc.ctx)) return -11;

        id<MTLBuffer> ws = ps->ensure_workspace(acc.ctx, T, acc.is_split != 0, acc.n_ple > 0u);
        if (!ws) return -4;
        uint8_t *ws_base = (uint8_t *)[ws contents];
        const auto &L = ps->lay;
        const auto &bm = *acc.mtp;
        const auto &bl = bm.layer;

        Q4ScopedDynRefs dyn_refs(acc.ctx);
        LamqBufRef b_hw = dyn_refs.wrap(h_wide_view);
        if (!b_hw.buf) return -5;

        const bool gpu_tok = (use_gpu_tok != 0u && acc.has_gpu_embed != 0);
        LamqBufRef b_tok{ws, (NSUInteger)L.token_ids, (NSUInteger)((size_t)T * 4u)};
        if (gpu_tok) {
            if (!token_ids) return -5;
            std::memcpy(ws_base + L.token_ids, token_ids, (size_t)T * sizeof(int32_t));
        } else {
            if (!tok_emb_cpu) return -5;
            std::memcpy(ws_base + L.x_emb, tok_emb_cpu, (size_t)T * 2048u * 2u);
            b_tok = {ws, (NSUInteger)L.x_emb, (NSUInteger)((size_t)T * 2048u * 2u)};
        }

        auto b_cos = acc.ctx->wrap(cache->cos_table, true);
        auto b_sin = acc.ctx->wrap(cache->sin_table, true);
        auto c_kc  = acc.ctx->wrap(cache->k_cache, true);
        auto c_vc  = acc.ctx->wrap(cache->v_cache, true);
        auto c_qr  = acc.ctx->wrap(cache->qsa_k_raw, true);
        auto c_qc  = acc.ctx->wrap(cache->qsa_k_cmp, true);
        if (!b_cos.buf || !b_sin.buf || !c_kc.buf || !c_vc.buf || !c_qr.buf || !c_qc.buf) return -6;
        LamqBufRef c_ks{ws, 0, 0}, c_kb{ws, 0, 0}, c_vs{ws, 0, 0}, c_vb{ws, 0, 0};
        if (cache->kv_bits != 0u) {
            c_ks = acc.ctx->wrap(cache->k_scale, true);
            c_kb = acc.ctx->wrap(cache->k_bias, true);
            c_vs = acc.ctx->wrap(cache->v_scale, true);
            c_vb = acc.ctx->wrap(cache->v_bias, true);
            if (!c_ks.buf || !c_kb.buf || !c_vs.buf || !c_vb.buf) return -7;
        }

        LamqMtl4Pass pass;
        if (!pass.begin(acc.ctx, !acc.use_serial)) return -8;
        const LamqBufRef dummy{ws, 0, 0};

        // 1. Pre-norm embedding + 4-stream hidden (cfg.b=2 reads device int* token_ids from buffer 0!)
        {
            Q4Dims cfg{T, gpu_tok ? 2u : 0u, (uint32_t)acc.has_gpu_rows, 0u};
            pass.set_pso(ps->p_mtp_pre_norm);
            pass.set_buf(0, b_tok);
            pass.set_buf(1, b_hw);
            pass.set_buf(2, bm.norm_emb);
            pass.set_buf(3, bm.norm_hid);
            pass.set_buf(4, ws, L.mtp_en);
            pass.set_buf(5, ws, L.mtp_hn);
            pass.set_buf(6, acc.has_gpu_embed ? acc.embed_dense : dummy);
            pass.set_buf(7, acc.embed_rows.buf ? acc.embed_rows : dummy);
            pass.set_buf(8, ws, L.token_ids);
            pass.set_bytes(9, &cfg, sizeof(cfg));
            pass.dispatch_tgs(MTLSizeMake(T * 5u, 1, 1), MTLSizeMake(256, 1, 1));
            pass.barrier();
        }

        // 2. fc_emb[T] + fc_hid[4*T] via NAX GEMM
        ps->encode_linear(pass, bm.fc_emb, T, ws, L.mtp_en, ws, L.mtp_pe);
        ps->encode_linear(pass, bm.fc_hid, 4u * T, ws, L.mtp_hn, ws, L.mtp_ph);
        pass.barrier();

        // 3. Fused add + attn_hc.hc_norm
        {
            Q4Dims cfg{T, 0u, 0u, 0u};
            pass.set_pso(ps->p_mtp_fc_add_norm);
            pass.set_buf(0, ws, L.mtp_pe);
            pass.set_buf(1, ws, L.mtp_ph);
            pass.set_buf(2, bl.attn_hc.hc_norm);
            pass.set_buf(3, ws, L.h_a);
            pass.set_buf(4, ws, L.h_norm);
            pass.set_bytes(5, &cfg, sizeof(cfg));
            pass.dispatch_tgs(MTLSizeMake(T * 4u, 1, 1), MTLSizeMake(256, 1, 1));
            pass.barrier();
        }

        // 4. Attn HC Mixer
        ps->encode_hc(pass, bl.attn_hc, T, ws, L.h_norm, L.h_in, L.hc_inj);
        pass.barrier();

        // 5. kv_idx projection
        if (bm.kv_idx_lin.kind != Q4_LIN_NONE) {
            ps->encode_linear(pass, bm.kv_idx_lin, T, ws, L.h_in, ws, L.mtp_kv_idx);
        } else {
            ps->encode_bf16_raw(pass, bl.qsa_kv_idx_w, T, 1664u, 2048u, ws, L.h_in, ws, L.mtp_kv_idx);
        }
        pass.barrier();

        // 6. KV quant+store + IK ring/compressed update
        const uint32_t rope_off = (uint32_t)(1 + rope_delta);
        const uint32_t rope_start = start_pos + rope_off;
        {
            uint32_t kv_meta[7] = {T, start_pos, rope_start, cache->cap, 0u, 0u, 0u};
            pass.set_pso(ps->p_qsa_kv_store[kv_idx_mode]);
            pass.set_buf(0, ws, L.mtp_kv_idx);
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
            pass.dispatch_tgs(MTLSizeMake(T * 2u, 1, 1), MTLSizeMake(256, 1, 1));
        }
        {
            uint32_t ik_meta[6] = {T, start_pos, cache->raw_ring, 0u, rope_off, cache->raw_width ? cache->raw_width : 256u};
            q4_internal_invalidate_qsa_key(eng, -1, start_pos);
            pass.set_pso(ps->p_qsa_update_ik);
            pass.set_buf(0, ws, L.mtp_kv_idx);
            pass.set_buf(1, bl.qsa_idx_k_norm);
            pass.set_buf(2, b_cos);
            pass.set_buf(3, b_sin);
            pass.set_buf(4, c_qr);
            pass.set_buf(5, c_qc);
            pass.set_buf(6, dummy);
            pass.set_buf(7, dummy);
            pass.set_bytes(8, ik_meta, sizeof(ik_meta));
            pass.dispatch_tgs(MTLSizeMake(1, 1, 1), MTLSizeMake(128, 1, 1));
        }

        return (pass.commit_and_wait() == 0) ? 0 : -20;
    }
}

int q4_engine_df2_prefill_kv(
    Q4NativeEngine *eng,
    const Q4DF2CacheDesc *cache,
    LamqPtrView aux_hidden,
    uint32_t T,
    uint32_t start_pos
) {
    if (!eng || !cache || T == 0u || T > 2u * kMaxPackedPrefillT || aux_hidden.ptr == 0u) return -1;
    Q4PrefillAccess acc;
    if (!q4_internal_get_prefill_access(eng, acc)) return -1;
    if (!acc.df2 || !acc.df2->bound || !acc.ctx->supports_metal4) return -2;
    if (T > kMaxPackedPrefillT) {
        const uint64_t row_bytes = (uint64_t)acc.df2->fc.K * 2ULL;
        for (uint32_t off = 0u; off < T; off += kMaxPackedPrefillT) {
            const uint32_t sub = std::min<uint32_t>(kMaxPackedPrefillT, T - off);
            LamqPtrView sub_aux{aux_hidden.ptr + (uint64_t)off * row_bytes, (uint64_t)sub * row_bytes};
            const int rc = q4_engine_df2_prefill_kv(eng, cache, sub_aux, sub, start_pos + off);
            if (rc != 0) return rc;
        }
        return 0;
    }

    @autoreleasepool {
        if (!*acc.prefill_slot) *acc.prefill_slot = new Q4PrefillState();
        Q4PrefillState *ps = *acc.prefill_slot;
        if (!ps->cache_psos(acc.ctx)) return -11;

        id<MTLBuffer> ws = ps->ensure_workspace(acc.ctx, T, acc.is_split != 0, acc.n_ple > 0u);
        if (!ws) return -4;
        const auto &L = ps->lay;
        const auto &df = *acc.df2;

        Q4ScopedDynRefs dyn_refs(acc.ctx);
        LamqBufRef b_aux = dyn_refs.wrap(aux_hidden);
        if (!b_aux.buf) return -5;

        LamqBufRef kr[8], vr[8];
        for (uint32_t li = 0u; li < df.n_layers; ++li) {
            kr[li] = acc.ctx->wrap(cache->k_ring[li], true);
            vr[li] = acc.ctx->wrap(cache->v_ring[li], true);
            if (!kr[li].buf || !vr[li].buf) return -6;
        }

        uint32_t eps_u = 0u, lth_u = 0u;
        std::memcpy(&eps_u, &df.rms_norm_eps, 4u);
        std::memcpy(&lth_u, &df.log_rope_theta, 4u);

        LamqMtl4Pass pass;
        if (!pass.begin(acc.ctx, !acc.use_serial)) return -9;

        ps->encode_linear(pass, df.fc, T, b_aux.buf, b_aux.offset, ws, L.df2_x_a);
        pass.barrier();

        {
            Q4Dims cfg{T, eps_u, 0u, 0u};
            pass.set_pso(df.p_rmsnorm);
            pass.set_buf(0, ws, L.df2_x_a);
            pass.set_buf(1, df.hidden_norm);
            pass.set_buf(2, ws, L.df2_x_b);
            pass.set_bytes(3, &cfg, sizeof(cfg));
            pass.dispatch_tgs(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
            pass.barrier();
        }

        const uint32_t rope_off = (uint32_t)((int32_t)start_pos + cache->rope_delta);
        uint32_t meta[7] = {T, start_pos, rope_off, cache->cap, cache->ring_cap, eps_u, lth_u};
        for (uint32_t li = 0u; li < df.n_layers; ++li) {
            ps->encode_linear(pass, df.layers[li].kv_proj, T, ws, L.df2_x_b, ws, L.df2_kv);
            pass.barrier();

            pass.set_pso(df.p_store_kv);
            pass.set_buf(0, ws, L.df2_kv);
            pass.set_buf(1, df.layers[li].k_norm);
            pass.set_buf(2, kr[li]);
            pass.set_buf(3, vr[li]);
            pass.set_bytes(4, meta, sizeof(meta));
            pass.dispatch_tgs(MTLSizeMake(T * 2u, 1, 1), MTLSizeMake(128, 1, 1));
            if (li + 1u < df.n_layers) pass.barrier();
        }

        return (pass.commit_and_wait() == 0) ? 0 : -10;
    }
}

} // extern "C"
