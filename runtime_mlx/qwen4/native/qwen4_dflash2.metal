#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Qwen4 DFlash2 Pure Metal 4 Block-Diffusion Drafter Kernels
// Supports: 5-layer sliding-window attention (H=2048, Q=16x128, KV=2x128, I=6144),
// 2-tap dynamic grouped causal conv (128x16), 131K top-16 extraction, and
// Q4/Q8/BF16 GPU codebook bilinear lattice scoring — all in ONE Metal 4 CB!
// ============================================================================

struct DF2Dims {
    uint a;
    uint b;
    uint c;
    uint d;
};

// 1. Standard multiplicative RMSNorm (x * rsqrt(mean(x^2) + eps) * w), D=2048.
// Grid: (T, 1, 1), TG: (256, 1, 1).
kernel void df2_rmsnorm_2048_bf16(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device bfloat*       y [[buffer(2)]],
    constant DF2Dims&  cfg [[buffer(3)]], // a=T, b=as_type<uint>(eps)
    uint t    [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (t >= cfg.a) return;
    const float eps = as_type<float>(cfg.b);
    const ulong off = (ulong)t * 2048u;
    float vals[8];
    float ss = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        const uint j = tid + k * 256u;
        const float v = (float)x[off + j];
        vals[k] = v;
        ss = fma(v, v, ss);
    }
    threadgroup float red[8];
    ss = simd_sum(ss);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) tot += red[i];
    const float inv = metal::precise::rsqrt(tot * (1.0f / 2048.0f) + eps);
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        const uint j = tid + k * 256u;
        y[off + j] = (bfloat)(vals[k] * inv * (float)w[j]);
    }
}

// 2. 2-tap token-conditioned grouped causal conv (128 groups x 16 dims = 2048).
// coeffs layout: [blk, 2 (in/out), 2 (tap0/tap1), 128 (groups)] -> stride 512/tok.
// base layout:   [2 (in/out), 2 (tap0/tap1), 128, 16] -> stride 4096 per half.
// Optional fused residual add (`add_res != 0`): out[t, j] = bf16(res[t, j] + conv_out).
// Grid: (blk * 8, 1, 1), TG: (256, 1, 1).
kernel void df2_gconv_2tap_bf16(
    const device bfloat* x      [[buffer(0)]], // [blk, 2048]
    const device bfloat* coeffs [[buffer(1)]], // [blk, 512]
    const device bfloat* base_k [[buffer(2)]], // [2, 2, 2048]
    const device bfloat* res_in [[buffer(3)]], // [blk, 2048] (when add_res != 0)
    device bfloat*       out    [[buffer(4)]], // [blk, 2048]
    constant DF2Dims&    cfg    [[buffer(5)]], // a=blk, b=half_sel(0 or 1), c=add_res
    uint gid [[thread_position_in_grid]]
) {
    const uint t = gid >> 11u;
    if (t >= cfg.a) return;
    const uint j = gid & 2047u;
    const uint grp = j >> 4u; // 0..127 (group_size = 16)
    const uint half_sel = cfg.b;

    const ulong c_base = (ulong)t * 512u + (ulong)half_sel * 256u;
    const ulong b_base = (ulong)half_sel * 4096u;
    const float c0 = (float)(bfloat)((float)base_k[b_base + j] + (float)coeffs[c_base + grp]);
    const float x0 = (float)x[(ulong)t * 2048u + j];
    float acc = c0 * x0;
    if (t > 0u) {
        const float c1 = (float)(bfloat)((float)base_k[b_base + 2048u + j] + (float)coeffs[c_base + 128u + grp]);
        const float x1 = (float)x[(ulong)(t - 1u) * 2048u + j];
        acc = (float)(bfloat)acc + (float)(bfloat)(c1 * x1);
    }
    bfloat cv = (bfloat)acc;
    if (cfg.c != 0u) {
        cv = (bfloat)((float)res_in[(ulong)t * 2048u + j] + (float)cv);
    }
    out[(ulong)t * 2048u + j] = cv;
}

// 3A. Prep Q/K/V for DFlash2 block: q_norm(128) + k_norm(128) + full-dim non-traditional RoPE(128).
// qkv layout: [blk, 2560] = [q(16*128=2048), k(2*128=256), v(2*128=256)].
// Grid: (blk * 18, 1, 1), TG: (128, 1, 1) -> 0..15: Q heads, 16..17: K+V heads!
kernel void df2_prep_qkv_rope_bf16(
    const device bfloat* qkv    [[buffer(0)]], // [blk, 2560]
    const device bfloat* q_norm [[buffer(1)]], // [128]
    const device bfloat* k_norm [[buffer(2)]], // [128]
    device bfloat*       q_rot  [[buffer(3)]], // [16, blk, 128]
    device bfloat*       k_blk  [[buffer(4)]], // [2, blk, 128]
    device bfloat*       v_blk  [[buffer(5)]], // [2, blk, 128]
    constant uint*       meta   [[buffer(6)]], // [blk, rope_off, as_type<uint>(eps), as_type<uint>(inv_log_theta)]
    uint blk_id [[threadgroup_position_in_grid]],
    uint tid    [[thread_position_in_threadgroup]],
    uint sg     [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    const uint blk = meta[0];
    const uint t = blk_id / 18u;
    const uint h_all = blk_id % 18u;
    if (t >= blk) return;
    const float eps = as_type<float>(meta[2]);
    const float log_theta = as_type<float>(meta[3]); // log(10_000_000.0f)

    const bool is_q = (h_all < 16u);
    const uint h = is_q ? h_all : (h_all - 16u);
    const ulong src_off = (ulong)t * 2560u + (is_q ? ((ulong)h * 128u) : (2048u + (ulong)h * 128u));
    const float v = (float)qkv[src_off + tid];
    if (!is_q) {
        v_blk[((ulong)h * blk + t) * 128u + tid] = qkv[(ulong)t * 2560u + 2304u + (ulong)h * 128u + tid];
    }

    threadgroup float red[4];
    float ss = simd_sum(v * v);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = (red[0] + red[1]) + (red[2] + red[3]);
    const float inv = metal::precise::rsqrt(ss * (1.0f / 128.0f) + eps);
    const device bfloat* nw = is_q ? q_norm : k_norm;
    const bfloat vn = (bfloat)(v * inv * (float)nw[tid]);

    threadgroup float tg_x[128];
    tg_x[tid] = (float)vn;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Non-traditional RoPE (neox style): pairs (i, i + 64) for i = 0..63!
    const uint pair_i = (tid < 64u) ? tid : (tid - 64u);
    const float inv_freq = metal::precise::exp(-((float)(pair_i * 2u) * (1.0f / 128.0f)) * log_theta);
    const float angle = (float)(meta[1] + t) * inv_freq;
    const float cs = metal::precise::cos(angle);
    const float sn = metal::precise::sin(angle);
    const float x_cur = tg_x[tid];
    const float x_par = (tid < 64u) ? -tg_x[tid + 64u] : tg_x[tid - 64u];
    const bfloat rot = (bfloat)(x_cur * cs + x_par * sn);

    if (is_q) {
        q_rot[((ulong)h * blk + t) * 128u + tid] = rot;
    } else {
        k_blk[((ulong)h * blk + t) * 128u + tid] = rot;
    }
}

// 3B. Prep & store K/V from `kv [T, 512]` directly into sliding-window ring `k_ring/v_ring [2, cap, 128]`.
// Grid: (T * 2, 1, 1), TG: (128, 1, 1).
kernel void df2_store_kv_ring_bf16(
    const device bfloat* kv     [[buffer(0)]], // [T, 512]
    const device bfloat* k_norm [[buffer(1)]], // [128]
    device bfloat*       k_ring [[buffer(2)]], // [2, cap, 128]
    device bfloat*       v_ring [[buffer(3)]], // [2, cap, 128]
    constant uint*       meta   [[buffer(4)]], // [T, start_pos, rope_off, cap, ring_cap, as_type<uint>(eps), as_type<uint>(log_theta)]
    uint blk_id [[threadgroup_position_in_grid]],
    uint tid    [[thread_position_in_threadgroup]],
    uint sg     [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    const uint T = meta[0];
    const uint t = blk_id >> 1u;
    const uint h = blk_id & 1u;
    if (t >= T) return;
    const uint pos = meta[1] + t;
    const uint cap = meta[3];
    const uint ring_cap = meta[4];
    const uint slot = (pos < cap) ? pos : (pos % ring_cap);
    const float eps = as_type<float>(meta[5]);
    const float log_theta = as_type<float>(meta[6]);

    const float v = (float)kv[(ulong)t * 512u + (ulong)h * 128u + tid];
    v_ring[((ulong)h * cap + slot) * 128u + tid] = kv[(ulong)t * 512u + 256u + (ulong)h * 128u + tid];

    threadgroup float red[4];
    float ss = simd_sum(v * v);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = (red[0] + red[1]) + (red[2] + red[3]);
    const float inv = metal::precise::rsqrt(ss * (1.0f / 128.0f) + eps);
    const bfloat vn = (bfloat)(v * inv * (float)k_norm[tid]);

    threadgroup float tg_x[128];
    tg_x[tid] = (float)vn;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint pair_i = (tid < 64u) ? tid : (tid - 64u);
    const float inv_freq = metal::precise::exp(-((float)(pair_i * 2u) * (1.0f / 128.0f)) * log_theta);
    const float angle = (float)(meta[2] + t) * inv_freq;
    const float cs = metal::precise::cos(angle);
    const float sn = metal::precise::sin(angle);
    const float x_cur = tg_x[tid];
    const float x_par = (tid < 64u) ? -tg_x[tid + 64u] : tg_x[tid - 64u];
    k_ring[((ulong)h * cap + slot) * 128u + tid] = (bfloat)(x_cur * cs + x_par * sn);
}

// 4A. Split-K Sliding-Window Online-Softmax SDPA (H_Q=16, H_KV=2, D=128, BF16 ring + block KV!).
// Grid: (1, blk * 2, n_splits=8), TG: (256, 1, 1) -> 8 simdgroups = 8 Q heads per KV head, 4 dims/lane!
kernel void df2_sw_sdpa_splitk_bf16(
    const device bfloat* q_rot    [[buffer(0)]], // [16, blk, 128]
    const device bfloat* k_ring   [[buffer(1)]], // [2, cap, 128]
    const device bfloat* v_ring   [[buffer(2)]], // [2, cap, 128]
    const device bfloat* k_blk    [[buffer(3)]], // [2, blk, 128]
    const device bfloat* v_blk    [[buffer(4)]], // [2, blk, 128]
    device float*        o_part   [[buffer(5)]], // [8, 16, blk, 128]
    device float*        lse_part [[buffer(6)]], // [8, 16, blk]
    constant uint*       meta     [[buffer(7)]], // [blk, seen, cap, ring_cap, window, is_causal, n_splits]
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint  sg    [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const uint blk = meta[0];
    const uint seen = meta[1];
    const uint cap = meta[2];
    const uint ring_cap = meta[3];
    const uint window = meta[4];
    const bool is_causal = (meta[5] != 0u);
    const uint n_splits = meta[6];

    const uint sp = tg_id.z;
    const uint h_kv = tg_id.y & 1u;
    const uint t = tg_id.y >> 1u;
    const uint h_q = h_kv * 8u + sg;
    const uint d0 = lane * 4u;

    const uint l_ctx = min(seen, ring_cap);
    const uint total_k = l_ctx + blk;
    const uint chunk = (total_k + n_splits - 1u) / n_splits;
    const uint j_start = sp * chunk;
    const uint j_end = min(total_k, j_start + chunk);

    constexpr float SCALE = 0.08838834764831845f; // 1 / sqrt(128)
    const ulong q_off = ((ulong)h_q * blk + t) * 128u + d0;
    float4 q_reg = float4(*(const device bfloat4*)(q_rot + q_off)) * SCALE;
    float4 o_reg = float4(0.0f);
    float m_i = -1e38f;
    float l_i = 0.0f;

    const int q_pos = (int)(seen + t);
    const int min_k_pos = q_pos - (int)window;
    const uint ring_head = (seen > ring_cap) ? (seen % ring_cap) : 0u;

    threadgroup bfloat tg_k[8u * 128u];
    threadgroup bfloat tg_v[8u * 128u];
    threadgroup uint   tg_val[8];

    for (uint j0 = j_start; j0 < j_end; j0 += 8u) {
        const uint j = j0 + sg;
        bool ok = false;
        const device bfloat* kp = nullptr;
        const device bfloat* vp = nullptr;
        if (j < j_end) {
            if (j < l_ctx) {
                const int k_pos = (seen <= ring_cap)
                    ? (int)j
                    : ((int)(seen - ring_cap) + (int)((j + ring_cap - ring_head) % ring_cap));
                if (k_pos > min_k_pos && k_pos < (int)seen) {
                    ok = true;
                    const ulong ro = ((ulong)h_kv * cap + j) * 128u + d0;
                    kp = k_ring + ro;
                    vp = v_ring + ro;
                }
            } else {
                const uint bi = j - l_ctx;
                if (!is_causal || bi <= t) {
                    ok = true;
                    const ulong bo = ((ulong)h_kv * blk + bi) * 128u + d0;
                    kp = k_blk + bo;
                    vp = v_blk + bo;
                }
            }
        }
        if (lane == 0u) tg_val[sg] = ok ? 1u : 0u;
        if (ok) {
            *(threadgroup bfloat4*)(tg_k + sg * 128u + d0) = *(const device bfloat4*)kp;
            *(threadgroup bfloat4*)(tg_v + sg * 128u + d0) = *(const device bfloat4*)vp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            if (tg_val[r] == 0u) continue;
            const uint ro = r * 128u + d0;
            const float4 kv = float4(*(threadgroup bfloat4*)(tg_k + ro));
            const float s = simd_sum(dot(q_reg, kv));
            const float m_new = max(m_i, s);
            const float alpha = (l_i > 0.0f) ? metal::exp(m_i - m_new) : 0.0f;
            const float p = metal::exp(s - m_new);
            l_i = l_i * alpha + p;
            m_i = m_new;
            const float4 vv = float4(*(threadgroup bfloat4*)(tg_v + ro));
            o_reg = fma(float4(p), vv, o_reg * alpha);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const ulong o_off = (((ulong)sp * 16u + h_q) * blk + t) * 128u + d0;
    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    *(device float4*)(o_part + o_off) = o_reg * inv_l;
    if (lane == 0u) {
        lse_part[((ulong)sp * 16u + h_q) * blk + t] = (l_i > 0.0f) ? (m_i + metal::log(l_i)) : -1e38f;
    }
}

// 4B. Merge 8 SDPA splits -> att_out [blk, 2048] bf16. Grid: (blk * 16, 1, 1), TG: (128, 1, 1).
kernel void df2_sw_sdpa_merge_bf16(
    const device float*  o_part   [[buffer(0)]], // [8, 16, blk, 128]
    const device float*  lse_part [[buffer(1)]], // [8, 16, blk]
    device bfloat*       out      [[buffer(2)]], // [blk, 2048]
    constant DF2Dims&    cfg      [[buffer(3)]], // a=blk, b=n_splits(8)
    uint blk_id [[threadgroup_position_in_grid]],
    uint tid    [[thread_position_in_threadgroup]]
) {
    const uint blk = cfg.a;
    const uint t = blk_id >> 4u;
    const uint h = blk_id & 15u;
    if (t >= blk) return;
    const uint n_sp = cfg.b;
    float lse[8];
    float mx = -1e38f;
    for (uint s = 0u; s < n_sp; ++s) {
        lse[s] = lse_part[((ulong)s * 16u + h) * blk + t];
        mx = max(mx, lse[s]);
    }
    float w[8];
    float wsum = 0.0f;
    for (uint s = 0u; s < n_sp; ++s) {
        w[s] = metal::exp(lse[s] - mx);
        wsum += w[s];
    }
    const float inv_w = 1.0f / max(wsum, 1e-30f);
    float acc = 0.0f;
    for (uint s = 0u; s < n_sp; ++s) {
        acc = fma(o_part[(((ulong)s * 16u + h) * blk + t) * 128u + tid], w[s] * inv_w, acc);
    }
    out[((ulong)t * 16u + h) * 128u + tid] = (bfloat)acc;
}

// 5. SwiGLU on gate_up [blk, 2*inter] -> mid [blk, inter] (inter=6144).
// Grid: (ceil(blk * inter / 256), 1, 1), TG: (256, 1, 1).
kernel void df2_swiglu_bf16(
    const device bfloat* gu  [[buffer(0)]],
    device bfloat*       out [[buffer(1)]],
    constant DF2Dims&    cfg [[buffer(2)]], // a=blk, b=inter
    uint gid [[thread_position_in_grid]]
) {
    const uint inter = cfg.b;
    const uint total = cfg.a * inter;
    if (gid >= total) return;
    const uint t = gid / inter;
    const uint j = gid % inter;
    const float g = (float)gu[(ulong)t * (inter * 2u) + j];
    const float u = (float)gu[(ulong)t * (inter * 2u) + inter + j];
    out[gid] = (bfloat)((g / (1.0f + metal::precise::exp(-g))) * u);
}

// 6. Residual add: dst[i] = bf16(a[i] + b[i]).
kernel void df2_res_add_bf16(
    const device bfloat* a   [[buffer(0)]],
    const device bfloat* b   [[buffer(1)]],
    device bfloat*       dst [[buffer(2)]],
    constant DF2Dims&    cfg [[buffer(3)]], // a=total_elems
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= cfg.a) return;
    dst[gid] = (bfloat)((float)a[gid] + (float)b[gid]);
}

// 7. Build initial block input: x[0] = anchor_emb[0], x[1..blk-1] = mask_emb[0].
// When cfg.b != 0: looks up anchor_id (cfg.d) directly from GPU embed_table (with optional gpu_rows if cfg.c != 0)!
// Grid: (blk * 8, 1, 1), TG: (256, 1, 1).
kernel void df2_init_block_bf16(
    const device bfloat* anchor_emb  [[buffer(0)]], // [2048] (when cfg.b == 0)
    const device bfloat* embed_table [[buffer(1)]], // [V_gpu, 2048] (when cfg.b != 0)
    const device int*    gpu_rows    [[buffer(2)]], // [V] (when cfg.c != 0)
    const device bfloat* mask_emb    [[buffer(3)]], // [2048]
    device bfloat*       x_out       [[buffer(4)]], // [blk, 2048]
    constant DF2Dims&    cfg         [[buffer(5)]], // a=blk, b=use_gpu_embed, c=has_gpu_rows, d=anchor_id
    uint gid [[thread_position_in_grid]]
) {
    const uint t = gid >> 11u;
    if (t >= cfg.a) return;
    const uint j = gid & 2047u;
    if (t == 0u) {
        if (cfg.b != 0u) {
            int row = (int)cfg.d;
            if (cfg.c != 0u) row = gpu_rows[row];
            x_out[gid] = embed_table[(ulong)(uint)row * 2048u + j];
        } else {
            x_out[gid] = anchor_emb[j];
        }
    } else {
        x_out[gid] = mask_emb[j];
    }
}

// 8. Exact 2-Pass Top-16 over [gamma, V] logits (131K wide draft vocab -> ~25 us!).
// Pass 1: Grid (64, gamma, 1), TG (256, 1, 1) -> extracts top-16 per chunk into part_ids/part_vals [gamma, 64*16].
kernel void df2_topk16_part_f32(
    const device float* logits    [[buffer(0)]], // [gamma, V]
    device uint*        part_ids  [[buffer(1)]], // [gamma, 1024]
    device float*       part_vals [[buffer(2)]], // [gamma, 1024]
    constant DF2Dims&   cfg       [[buffer(3)]], // a=gamma, b=V, c=64
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 tid2  [[thread_position_in_threadgroup]],
    uint  sg    [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const uint tid = tid2.x;
    const uint blk = tg_id.x;
    const uint g = tg_id.y;
    if (g >= cfg.a) return;
    const uint V = cfg.b;
    const uint n_parts = cfg.c;
    const uint chunk = (V + n_parts - 1u) / n_parts;
    const uint lo = blk * chunk;
    const uint hi = min(V, lo + chunk);
    const device float* row = logits + (ulong)g * V;

    // Each thread keeps its own top-2? No: 16 iterative argmaxes over chunk? Better:
    // Each thread keeps top-1 across chunk? No, multiple winners could share a thread!
    // Keeping top-4 per thread (256 threads x 4 = 1024) or scanning 16 times?
    // Wait: chunk = 131348 / 64 = 2052 elements -> only 8 elements/thread!
    // Each thread loads ALL 9 elements into registers `lv[9], li[9]` ONCE, then 16 simd_max rounds in registers!
    float lv[16];
    uint  li[16];
    uint cnt = 0u;
    for (uint i = lo + tid; i < hi && cnt < 16u; i += 256u) {
        lv[cnt] = row[i];
        li[cnt] = i;
        ++cnt;
    }

    threadgroup float tg_v[8];
    threadgroup uint  tg_i[8];
    const ulong dst = ((ulong)g * n_parts + blk) * 16u;

    for (uint r = 0u; r < 16u; ++r) {
        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        uint bk = 0u;
        for (uint k = 0u; k < cnt; ++k) {
            if (lv[k] > bv) { bv = lv[k]; bi = li[k]; bk = k; }
        }
        const float sm = simd_max(bv);
        const uint si = simd_min((bv == sm) ? bi : 0xFFFFFFFFu);
        if (lane == 0u) { tg_v[sg] = sm; tg_i[sg] = si; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gv = tg_v[0];
        uint gi = tg_i[0];
        #pragma unroll
        for (uint s = 1u; s < 8u; ++s) {
            if (tg_v[s] > gv || (tg_v[s] == gv && tg_i[s] < gi)) { gv = tg_v[s]; gi = tg_i[s]; }
        }
        if (bi == gi && cnt > 0u) lv[bk] = -INFINITY;
        if (tid == 0u) {
            part_ids[dst + r] = gi;
            part_vals[dst + r] = gv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Pass 2: Grid (gamma, 1, 1), TG (256, 1, 1) -> merges 1024 candidates into exact top-16!
// Applies optional output_multiplier, final_logit_softcapping, and maps local_id -> vocab_id via d_ids (if has_d_ids).
kernel void df2_topk16_merge_f32(
    const device uint*  part_ids   [[buffer(0)]], // [gamma, 1024]
    const device float* part_vals  [[buffer(1)]], // [gamma, 1024]
    const device int*   d_ids      [[buffer(2)]], // [V_draft] or dummy
    device int*         cand_ids   [[buffer(3)]], // [gamma, 16]
    device float*       unary_vals [[buffer(4)]], // [gamma, 16]
    constant uint*      meta       [[buffer(5)]], // [gamma, n_in(1024), has_d_ids, as_type<uint>(out_mult), as_type<uint>(softcap)]
    uint g    [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (g >= meta[0]) return;
    const uint n_in = meta[1];
    const bool has_d = (meta[2] != 0u);
    const float out_mult = as_type<float>(meta[3]);
    const float softcap = as_type<float>(meta[4]);

    float lv[4];
    uint  li[4];
    const ulong src = (ulong)g * n_in;
    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        const uint idx = tid + k * 256u;
        lv[k] = (idx < n_in) ? part_vals[src + idx] : -INFINITY;
        li[k] = (idx < n_in) ? part_ids[src + idx] : 0xFFFFFFFFu;
    }

    threadgroup float tg_v[8];
    threadgroup uint  tg_i[8];
    for (uint r = 0u; r < 16u; ++r) {
        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        uint bk = 0u;
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            if (lv[k] > bv) { bv = lv[k]; bi = li[k]; bk = k; }
        }
        const float sm = simd_max(bv);
        const uint si = simd_min((bv == sm) ? bi : 0xFFFFFFFFu);
        if (lane == 0u) { tg_v[sg] = sm; tg_i[sg] = si; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gv = tg_v[0];
        uint gi = tg_i[0];
        #pragma unroll
        for (uint s = 1u; s < 8u; ++s) {
            if (tg_v[s] > gv || (tg_v[s] == gv && tg_i[s] < gi)) { gv = tg_v[s]; gi = tg_i[s]; }
        }
        if (bi == gi) lv[bk] = -INFINITY;
        if (tid == 0u) {
            float v_out = gv * out_mult;
            if (softcap > 0.0f) v_out = metal::precise::tanh(v_out / softcap) * softcap;
            cand_ids[(ulong)g * 16u + r] = has_d ? d_ids[gi] : (int)gi;
            unary_vals[(ulong)g * 16u + r] = v_out;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 9. Bilinear Path-Selector Lattice Scoring: scores[e, p, c] = unary[e, c] + dot(pred[e,p]*h_sel[e], succ[e,c])!
// Supports GPU codebooks in BF16 (bits=16), Q8_G64 (bits=8), or Q4_G64 (bits=4), selector_rank R=256, K=16!
// Grid: (gamma, 1, 1), TG: (256, 1, 1) -> 8 simdgroups x 32 lanes (each thread = 1 rank dim r=0..255!).
kernel void df2_lattice_scores_f32(
    const device bfloat* h_sel      [[buffer(0)]], // [gamma, 256]
    const device int*    cand_ids   [[buffer(1)]], // [gamma, 16]
    const device float*  unary_vals [[buffer(2)]], // [gamma, 16]
    const device void*   pred_w     [[buffer(3)]], // [V, ...]
    const device bfloat* pred_sc    [[buffer(4)]], // [V, 4] (if bits < 16)
    const device bfloat* pred_bi    [[buffer(5)]], // [V, 4] (if bits < 16)
    const device void*   succ_w     [[buffer(6)]],
    const device bfloat* succ_sc    [[buffer(7)]],
    const device bfloat* succ_bi    [[buffer(8)]],
    device float*        scores_out [[buffer(9)]], // [gamma, 16, 16]
    constant uint*       meta       [[buffer(10)]], // [gamma, anchor_id, cb_bits(4/8/16)]
    uint e    [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (e >= meta[0]) return;
    const uint anchor_id = meta[1];
    const uint bits = meta[2];
    const uint g = tid >> 6u; // group of 64 out of 256 -> 0..3

    auto deq_elem = [&](const device void* w, const device bfloat* sc, const device bfloat* bi, uint vid) -> float {
        if (bits == 16u) {
            return (float)((const device bfloat*)w)[(ulong)vid * 256u + tid];
        } else if (bits == 8u) {
            const uint word = ((const device uint*)w)[(ulong)vid * 64u + (tid >> 2u)];
            const uint q = (word >> ((tid & 3u) * 8u)) & 255u;
            const ulong so = (ulong)vid * 4u + g;
            return (float)(bfloat)((float)q * (float)sc[so] + (float)bi[so]);
        } else {
            const uint word = ((const device uint*)w)[(ulong)vid * 32u + (tid >> 3u)];
            const uint q = (word >> ((tid & 7u) * 4u)) & 15u;
            const ulong so = (ulong)vid * 4u + g;
            return (float)(bfloat)((float)q * (float)sc[so] + (float)bi[so]);
        }
    };

    const float hs = (float)h_sel[(ulong)e * 256u + tid];
    // Load all 16 successor keys for slot e into registers (16 floats/thread)!
    float sk[16];
    #pragma unroll
    for (uint c = 0u; c < 16u; ++c) {
        const uint cid = (uint)cand_ids[(ulong)e * 16u + c];
        sk[c] = deq_elem(succ_w, succ_sc, succ_bi, cid);
    }

    threadgroup float red[8];
    const uint n_preds = (e == 0u) ? 1u : 16u;
    for (uint p = 0u; p < n_preds; ++p) {
        const uint pid = (e == 0u) ? anchor_id : (uint)cand_ids[(ulong)(e - 1u) * 16u + p];
        const float pv = (float)(bfloat)(deq_elem(pred_w, pred_sc, pred_bi, pid) * hs);
        #pragma unroll
        for (uint c = 0u; c < 16u; ++c) {
            float ss = simd_sum(pv * sk[c]);
            if (lane == 0u) red[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float dot_v = (red[0] + red[1]) + (red[2] + red[3]) + (red[4] + red[5]) + (red[6] + red[7]);
                const float val = unary_vals[(ulong)e * 16u + c] + dot_v;
                if (e == 0u) {
                    // Broadcast slot 0 across all 16 rows for exact API parity!
                    for (uint pr = 0u; pr < 16u; ++pr) {
                        scores_out[(ulong)pr * 16u + c] = val;
                    }
                } else {
                    scores_out[((ulong)e * 16u + p) * 16u + c] = val;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
