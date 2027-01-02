#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct FastArenaRing FastArenaRing;

FastArenaRing *arena_create(
    uint64_t capacity_bytes,
    uint64_t bypass_headroom,
    uint64_t ring_headroom,
    void *slab_base,
    int32_t n_pages,
    uint64_t page_words,
    int32_t max_slots_per_page,
    int num_workers,
    int dyn_quota_enabled,
    int dry_run
);
void arena_destroy(FastArenaRing *a);
void arena_set_rate_spec(FastArenaRing *a, int rate_id, uint32_t rec_bytes);
void arena_register_layer(
    FastArenaRing *a,
    int layer_idx,
    int fd,
    int32_t n_experts,
    const uint8_t *rates,
    const uint32_t *sizes,
    const int64_t *file_offs,
    double init_quota,
    double weight
);
void arena_configure_layer_dual_fd(FastArenaRing *a, int layer_idx, int fd_dir, int is_dsa);
void arena_set_io_policy(FastArenaRing *a, int max_p1_workers, int dual_fd_decode, int smooth_overhang);
void arena_import_layer_freq(FastArenaRing *a, int layer_idx, const float *freqs, int32_t count);
void arena_import_free_pages(FastArenaRing *a, const int32_t *pages, int32_t count);
void arena_import_free_slots(FastArenaRing *a, int rate_id, const uint64_t *word_offs, int32_t count);
void arena_import_hot(
    FastArenaRing *a,
    const int32_t *layer_idxs,
    const int32_t *expert_idxs,
    const uint64_t *word_offs,
    const uint8_t *tiers,
    const uint8_t *seen_cnts,
    const float *freqs,
    int32_t count
);
int arena_resolve_layer(
    FastArenaRing *a,
    int layer_idx,
    const int32_t *ids,
    int32_t n,
    uint32_t *out_blocks,
    uint8_t *out_rates,
    int32_t *out_l1_misses
);
int arena_resolve_layer_split(
    FastArenaRing *a,
    int layer_idx,
    const int32_t *ids,
    int32_t n,
    int32_t top_k,
    int32_t max_m,
    uint32_t *r_blocks,
    uint8_t *r_rates,
    uint32_t *r_cnt,
    uint8_t *r_slots,
    uint8_t *r_tok,
    uint32_t *p_blocks,
    uint8_t *p_rates,
    uint32_t *p_cnt,
    uint8_t *p_slots,
    uint8_t *p_tok,
    uint32_t *inv_perm,
    int32_t *counts8
);
int arena_join_layer(FastArenaRing *a);
void arena_flush_all(FastArenaRing *a);
void arena_check_absent(
    const FastArenaRing *a,
    int layer_idx,
    const int32_t *ids,
    int32_t n,
    uint8_t *out_absent
);
void arena_get_stats(const FastArenaRing *a, uint64_t *out12);
int32_t arena_active_la_count(const FastArenaRing *a);
double arena_service_ms_ewma(const FastArenaRing *a);
int arena_pred_init(
    FastArenaRing *a,
    int32_t rank,
    int32_t top_k,
    int32_t scan_k,
    const float *biases,
    const float *wn_ratio,
    const double *w_init,
    const double *w,
    const double *g2,
    const double *b_layer,
    const double *g2_layer,
    const float *rec_dec,
    const float *online_freq
);
void arena_pred_set_bilin(
    FastArenaRing *a,
    int layer_idx,
    const uint16_t *u_f16,
    const uint16_t *v_f16,
    float bilin_scale
);
void arena_pred_set_params(
    FastArenaRing *a,
    double theta_t1,
    double theta_tm,
    double kappa_t1,
    double kappa_tm,
    double c_slack_t1_gdp,
    double c_slack_t1_dsa,
    double c_slack_tm_gdp,
    double c_slack_tm_dsa,
    int32_t max_sub_t1,
    int32_t max_sub_tm
);
int arena_prepare_lookahead(
    FastArenaRing *a,
    int next_layer_idx,
    const float *scores,
    int32_t t_len,
    int is_dsa
);
int arena_commit_lookahead(FastArenaRing *a, int next_layer_idx);
int arena_submit_oco_lookahead(
    FastArenaRing *a,
    int next_layer_idx,
    const float *scores,
    int32_t t_len,
    int is_dsa
);
int arena_verify_invariants(const FastArenaRing *a);
int32_t arena_last_l1_misses(const FastArenaRing *a);

/* Non-evicting batched prefill helpers (reuse ST_HOT arena slots, stream cold experts in file order) */
void arena_prefill_prepare(FastArenaRing *a);
int arena_prefill_partition(
    FastArenaRing *a,
    int layer_idx,
    const uint32_t *active_experts,
    const uint32_t *active_counts,
    int32_t n_active,
    uint32_t *hit_indices,
    uint32_t *hit_blocks,
    uint8_t *hit_rates,
    int32_t *out_n_hits,
    uint32_t *miss_indices,
    int64_t *miss_file_offs,
    uint32_t *miss_sizes,
    uint8_t *miss_rates,
    int32_t *out_n_misses
);
int arena_prefill_submit_batch(
    FastArenaRing *a,
    int layer_idx,
    const int64_t *file_offs,
    const uint32_t *sizes,
    void *staging_base,
    const uint64_t *dst_byte_offs,
    int32_t count,
    int32_t *out_jids,
    int32_t max_jids
);
int arena_prefill_wait_batch(FastArenaRing *a, const int32_t *jids, int32_t n_jids);
uint64_t arena_prefill_layer_free_budget(const FastArenaRing *a, int layer_idx);
int arena_prefill_admit_if_free(
    FastArenaRing *a,
    int layer_idx,
    uint32_t expert_id,
    const void *src_bytes,
    uint32_t nbytes
);

#ifdef __cplusplus
}
#endif
