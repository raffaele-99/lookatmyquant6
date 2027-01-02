#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct OnlineSAM OnlineSAM;

int build_rev_sa(const uint32_t *tokens, int32_t n, int32_t *sa_out);

int32_t query_rev_sa(
    const uint32_t *tokens,
    int32_t n,
    int32_t max_end,
    const int32_t *sa,
    const uint32_t *q_tail,
    int32_t qlen,
    int32_t *best_end_out
);

int32_t query_rev_sa_multi(
    const uint32_t *tokens,
    int32_t n,
    int32_t max_end,
    const int32_t *sa,
    const uint32_t *q_tail,
    int32_t qlen,
    int32_t min_len,
    int32_t max_out,
    int32_t *ends_out,
    int32_t *lens_out
);

OnlineSAM *sam_create(int32_t init_len);
int sam_extend(OnlineSAM *sam, uint32_t tok);
int sam_extend_bulk(OnlineSAM *sam, const uint32_t *tokens, int32_t n);
int32_t sam_longest_prev_suffix(const OnlineSAM *sam, int32_t *prev_end_out);
void sam_free(OnlineSAM *sam);

int32_t duval_suffix_period(const uint32_t *s, int32_t m, int32_t *run_len_out);

#ifdef __cplusplus
}
#endif
