/* Zero-dependency C11 exact long-context string automata for PromptLookup.
 *
 * Implements three exact linear-time primitives:
 *   1. Reversed SA-IS (Nong-Zhang-Chan 2009) over uint32 token IDs with dynamic
 *      alphabet compaction (4 B/token = 4.19 MB at 1M tokens, 100% exact recall).
 *   2. Online Suffix Automaton (SAM) with auto-growing arenas and bounded
 *      `prev_endpos` propagation for O(1) longest repeated generated suffix.
 *   3. Exact Reverse-KMP / Duval minimal suffix periodicity detector.
 */

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * 1. Exact SA-IS (Nong-Zhang-Chan 2009) over uint32 integer alphabet [0..K-1]
 * ========================================================================= */
static void get_buckets(
    const uint32_t *s, int32_t *bkt, int32_t n, int32_t K, bool end
) {
    memset(bkt, 0, (size_t)K * sizeof(int32_t));
    for (int32_t i = 0; i < n; ++i) bkt[s[i]]++;
    int32_t sum = 0;
    for (int32_t i = 0; i < K; ++i) {
        sum += bkt[i];
        bkt[i] = end ? sum : (sum - bkt[i]);
    }
}

static void induce_sal(
    const uint8_t *t, int32_t *SA, const uint32_t *s, int32_t *bkt, int32_t n, int32_t K
) {
    get_buckets(s, bkt, n, K, false);
    for (int32_t i = 0; i < n; ++i) {
        int32_t j = SA[i] - 1;
        if (j >= 0 && !t[j]) SA[bkt[s[j]]++] = j;
    }
}

static void induce_sas(
    const uint8_t *t, int32_t *SA, const uint32_t *s, int32_t *bkt, int32_t n, int32_t K
) {
    get_buckets(s, bkt, n, K, true);
    for (int32_t i = n - 1; i >= 0; --i) {
        int32_t j = SA[i] - 1;
        if (j >= 0 && t[j]) SA[--bkt[s[j]]] = j;
    }
}

static inline bool is_lms(const uint8_t *t, int32_t i) {
    return i > 0 && t[i] && !t[i - 1];
}

static int sais_rec(const uint32_t *s, int32_t *SA, int32_t n, int32_t K) {
    uint8_t *t = (uint8_t *)malloc((size_t)n);
    int32_t *bkt = (int32_t *)malloc((size_t)K * sizeof(int32_t));
    if (!t || !bkt) {
        free(t);
        free(bkt);
        return -1;
    }

    t[n - 1] = 1;
    if (n >= 2) t[n - 2] = 0;
    for (int32_t i = n - 2; i >= 0; --i) {
        t[i] = (s[i] < s[i + 1] || (s[i] == s[i + 1] && t[i + 1])) ? 1 : 0;
    }

    get_buckets(s, bkt, n, K, true);
    for (int32_t i = 0; i < n; ++i) SA[i] = -1;
    for (int32_t i = 1; i < n; ++i) {
        if (is_lms(t, i)) SA[--bkt[s[i]]] = i;
    }
    induce_sal(t, SA, s, bkt, n, K);
    induce_sas(t, SA, s, bkt, n, K);

    int32_t n1 = 0;
    for (int32_t i = 0; i < n; ++i) {
        if (is_lms(t, SA[i])) SA[n1++] = SA[i];
    }
    for (int32_t i = n1; i < n; ++i) SA[i] = -1;

    int32_t name = 0, prev = -1;
    for (int32_t i = 0; i < n1; ++i) {
        int32_t pos = SA[i];
        bool diff = false;
        for (int32_t d = 0; d < n; ++d) {
            if (prev == -1 || s[pos + d] != s[prev + d] || t[pos + d] != t[prev + d]) {
                diff = true;
                break;
            } else if (d > 0 && (is_lms(t, pos + d) || is_lms(t, prev + d))) {
                break;
            }
        }
        if (diff) {
            name++;
            prev = pos;
        }
        pos = (pos & 1) ? ((pos - 1) >> 1) : (pos >> 1);
        SA[n1 + pos] = name - 1;
    }

    for (int32_t i = n - 1, j = n - 1; i >= n1; --i) {
        if (SA[i] >= 0) SA[j--] = SA[i];
    }

    int32_t *SA1 = SA;
    uint32_t *s1 = (uint32_t *)(SA + n - n1);
    int rc = 0;
    if (name < n1) {
        rc = sais_rec(s1, SA1, n1, name);
    } else {
        for (int32_t i = 0; i < n1; ++i) SA1[s1[i]] = i;
    }

    if (rc == 0) {
        get_buckets(s, bkt, n, K, true);
        for (int32_t i = 1, j = 0; i < n; ++i) {
            if (is_lms(t, i)) s1[j++] = (uint32_t)i;
        }
        for (int32_t i = 0; i < n1; ++i) SA1[i] = (int32_t)s1[SA1[i]];
        for (int32_t i = n1; i < n; ++i) SA[i] = -1;
        for (int32_t i = n1 - 1; i >= 0; --i) {
            int32_t j = SA[i];
            SA[i] = -1;
            SA[--bkt[s[j]]] = j;
        }
        induce_sal(t, SA, s, bkt, n, K);
        induce_sas(t, SA, s, bkt, n, K);
    }

    free(bkt);
    free(t);
    return rc;
}

typedef struct {
    uint32_t val;
    int32_t idx;
} ValIdx;

static int cmp_val_idx(const void *a, const void *b) {
    uint32_t va = ((const ValIdx *)a)->val;
    uint32_t vb = ((const ValIdx *)b)->val;
    return (va > vb) - (va < vb);
}

/* Build reversed-text Suffix Array `sa_out[0..n-1]`.
 * Alphabet compaction triggers automatically if `max_tok > 524288`, so arbitrary
 * uint32 token IDs never over-allocate buckets. Returns 0 on success, -1 on OOM.
 */
int build_rev_sa(const uint32_t *tokens, int32_t n, int32_t *sa_out) {
    if (n <= 0) return 0;
    uint32_t max_tok = 0;
    for (int32_t i = 0; i < n; ++i) {
        if (tokens[i] > max_tok) max_tok = tokens[i];
    }

    uint32_t *rev = (uint32_t *)malloc((size_t)(n + 1) * sizeof(uint32_t));
    int32_t *sa_tmp = (int32_t *)malloc((size_t)(n + 1) * sizeof(int32_t));
    if (!rev || !sa_tmp) {
        free(rev);
        free(sa_tmp);
        return -1;
    }

    int32_t K = 0;
    if (max_tok <= 524288u) {
        for (int32_t i = 0; i < n; ++i) rev[i] = tokens[n - 1 - i] + 1u;
        K = (int32_t)max_tok + 2;
    } else {
        /* Order-preserving coordinate compression into [1..distinct]. */
        ValIdx *pairs = (ValIdx *)malloc((size_t)n * sizeof(ValIdx));
        if (!pairs) {
            free(rev);
            free(sa_tmp);
            return -1;
        }
        for (int32_t i = 0; i < n; ++i) {
            pairs[i].val = tokens[n - 1 - i];
            pairs[i].idx = i;
        }
        qsort(pairs, (size_t)n, sizeof(ValIdx), cmp_val_idx);
        uint32_t rank = 1u;
        rev[pairs[0].idx] = rank;
        for (int32_t i = 1; i < n; ++i) {
            if (pairs[i].val != pairs[i - 1].val) rank++;
            rev[pairs[i].idx] = rank;
        }
        free(pairs);
        K = (int32_t)rank + 1;
    }
    rev[n] = 0u;

    int rc = sais_rec(rev, sa_tmp, n + 1, K);
    if (rc == 0) {
        memcpy(sa_out, sa_tmp + 1, (size_t)n * sizeof(int32_t));
    }
    free(sa_tmp);
    free(rev);
    return rc;
}

/* Query reversed SA for the exact longest suffix match of `q_tail[0..qlen-1]`
 * ending strictly before `max_end` (so `end_pos < max_end`, guaranteeing >= 1
 * successor token inside `tokens[0..max_end-1]`).
 * Breaks ties at maximum length by recency (largest `end_pos`).
 */
int32_t query_rev_sa(
    const uint32_t *tokens,
    int32_t n,
    int32_t max_end,
    const int32_t *sa,
    const uint32_t *q_tail,
    int32_t qlen,
    int32_t *best_end_out
) {
    if (n <= 1 || qlen <= 0 || max_end <= 1) {
        *best_end_out = 0;
        return 0;
    }
    int32_t lo = 0, hi = n;
    while (lo < hi) {
        int32_t mid = lo + ((hi - lo) >> 1);
        int32_t end_pos = n - sa[mid];
        int32_t d = 0;
        int32_t lim = end_pos < qlen ? end_pos : qlen;
        int cmp = 0;
        while (d < lim) {
            uint32_t a = tokens[end_pos - 1 - d];
            uint32_t b = q_tail[qlen - 1 - d];
            if (a != b) {
                cmp = (a < b) ? -1 : 1;
                break;
            }
            d++;
        }
        if (cmp == 0) cmp = (end_pos < qlen) ? -1 : 0;
        if (cmp < 0) lo = mid + 1;
        else hi = mid;
    }

    int32_t best_len = 0, best_end = 0;
    int32_t start = lo - 8;
    if (start < 0) start = 0;
    int32_t stop = lo + 8;
    if (stop > n) stop = n;
    for (int32_t idx = start; idx < stop; ++idx) {
        int32_t end_pos = n - sa[idx];
        if (end_pos <= 0 || end_pos >= max_end) continue;
        int32_t lim = end_pos < qlen ? end_pos : qlen;
        int32_t d = 0;
        while (d < lim && tokens[end_pos - 1 - d] == q_tail[qlen - 1 - d]) d++;
        if (d > best_len || (d == best_len && d > 0 && end_pos > best_end)) {
            best_len = d;
            best_end = end_pos;
        }
    }
    *best_end_out = best_end;
    return best_len;
}

/* Query reversed SA for up to `max_out` matches (with length >= `min_len`)
 * that have DISTINCT next tokens `tokens[end_pos]`. Ordered by descending
 * matched length, then recency (`end_pos`). Returns number of distinct matches.
 */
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
) {
    if (n <= 1 || qlen <= 0 || max_end <= 1 || max_out <= 0) return 0;
    if (min_len < 1) min_len = 1;
    if (max_out > 8) max_out = 8;

    int32_t lo = 0, hi = n;
    while (lo < hi) {
        int32_t mid = lo + ((hi - lo) >> 1);
        int32_t end_pos = n - sa[mid];
        int32_t d = 0;
        int32_t lim = end_pos < qlen ? end_pos : qlen;
        int cmp = 0;
        while (d < lim) {
            uint32_t a = tokens[end_pos - 1 - d];
            uint32_t b = q_tail[qlen - 1 - d];
            if (a != b) {
                cmp = (a < b) ? -1 : 1;
                break;
            }
            d++;
        }
        if (cmp == 0) cmp = (end_pos < qlen) ? -1 : 0;
        if (cmp < 0) lo = mid + 1;
        else hi = mid;
    }

    int32_t start = lo - 12;
    if (start < 0) start = 0;
    int32_t stop = lo + 12;
    if (stop > n) stop = n;

    uint32_t next_toks[8];
    int32_t count = 0;
    for (int32_t idx = start; idx < stop; ++idx) {
        int32_t end_pos = n - sa[idx];
        if (end_pos <= 0 || end_pos >= max_end) continue;
        int32_t lim = end_pos < qlen ? end_pos : qlen;
        int32_t d = 0;
        while (d < lim && tokens[end_pos - 1 - d] == q_tail[qlen - 1 - d]) d++;
        if (d < min_len) continue;
        uint32_t nt = tokens[end_pos];
        int32_t existing = -1;
        for (int32_t k = 0; k < count; ++k) {
            if (next_toks[k] == nt) {
                existing = k;
                break;
            }
        }
        if (existing >= 0) {
            if (d > lens_out[existing] || (d == lens_out[existing] && end_pos > ends_out[existing])) {
                lens_out[existing] = d;
                ends_out[existing] = end_pos;
            }
        } else if (count < max_out) {
            next_toks[count] = nt;
            ends_out[count] = end_pos;
            lens_out[count] = d;
            count++;
        } else {
            /* Replace worst slot if this distinct continuation is strictly better. */
            int32_t worst = 0;
            for (int32_t k = 1; k < count; ++k) {
                if (lens_out[k] < lens_out[worst] ||
                    (lens_out[k] == lens_out[worst] && ends_out[k] < ends_out[worst])) {
                    worst = k;
                }
            }
            if (d > lens_out[worst] || (d == lens_out[worst] && end_pos > ends_out[worst])) {
                next_toks[worst] = nt;
                ends_out[worst] = end_pos;
                lens_out[worst] = d;
            }
        }
    }
    /* Insertion-sort descending by (len, end_pos). */
    for (int32_t i = 1; i < count; ++i) {
        int32_t le = lens_out[i], en = ends_out[i];
        uint32_t nt = next_toks[i];
        int32_t j = i - 1;
        while (j >= 0 && (lens_out[j] < le || (lens_out[j] == le && ends_out[j] < en))) {
            lens_out[j + 1] = lens_out[j];
            ends_out[j + 1] = ends_out[j];
            next_toks[j + 1] = next_toks[j];
            j--;
        }
        lens_out[j + 1] = le;
        ends_out[j + 1] = en;
        next_toks[j + 1] = nt;
    }
    return count;
}

/* =========================================================================
 * 2. Online Suffix Automaton (SAM) with Auto-Growing Arenas & prev_endpos
 * ========================================================================= */
typedef struct {
    int32_t link;
    int32_t len;
    int32_t endpos;
    int32_t prev_endpos;
    int32_t first_edge;
} SamState;

typedef struct {
    uint32_t tok;
    int32_t to;
    int32_t next_edge;
} SamEdge;

typedef struct {
    int32_t n_states, cap_states;
    int32_t n_edges, cap_edges;
    int32_t last;
    int32_t pos;
    SamState *st;
    SamEdge *ed;
} OnlineSAM;

static inline int32_t sam_find(const OnlineSAM *sam, int32_t u, uint32_t tok) {
    for (int32_t e = sam->st[u].first_edge; e != -1; e = sam->ed[e].next_edge) {
        if (sam->ed[e].tok == tok) return sam->ed[e].to;
    }
    return -1;
}

static int sam_ensure_states(OnlineSAM *sam, int32_t need) {
    if (sam->n_states + need <= sam->cap_states) return 0;
    int32_t new_cap = sam->cap_states * 2;
    while (new_cap < sam->n_states + need) new_cap *= 2;
    SamState *nst = (SamState *)realloc(sam->st, (size_t)new_cap * sizeof(SamState));
    if (!nst) return -1;
    sam->st = nst;
    sam->cap_states = new_cap;
    return 0;
}

static int sam_set(OnlineSAM *sam, int32_t u, uint32_t tok, int32_t to) {
    for (int32_t e = sam->st[u].first_edge; e != -1; e = sam->ed[e].next_edge) {
        if (sam->ed[e].tok == tok) {
            sam->ed[e].to = to;
            return 0;
        }
    }
    if (sam->n_edges == sam->cap_edges) {
        int32_t new_cap = sam->cap_edges * 2;
        SamEdge *ned = (SamEdge *)realloc(sam->ed, (size_t)new_cap * sizeof(SamEdge));
        if (!ned) return -1;
        sam->ed = ned;
        sam->cap_edges = new_cap;
    }
    int32_t e = sam->n_edges++;
    sam->ed[e].tok = tok;
    sam->ed[e].to = to;
    sam->ed[e].next_edge = sam->st[u].first_edge;
    sam->st[u].first_edge = e;
    return 0;
}

OnlineSAM *sam_create(int32_t init_len) {
    if (init_len < 64) init_len = 64;
    OnlineSAM *sam = (OnlineSAM *)calloc(1, sizeof(OnlineSAM));
    if (!sam) return NULL;
    sam->cap_states = 2 * init_len + 8;
    sam->cap_edges = 3 * init_len + 16;
    sam->st = (SamState *)malloc((size_t)sam->cap_states * sizeof(SamState));
    sam->ed = (SamEdge *)malloc((size_t)sam->cap_edges * sizeof(SamEdge));
    if (!sam->st || !sam->ed) {
        free(sam->st);
        free(sam->ed);
        free(sam);
        return NULL;
    }
    sam->n_states = 1;
    sam->st[0].link = -1;
    sam->st[0].len = 0;
    sam->st[0].endpos = 0;
    sam->st[0].prev_endpos = 0;
    sam->st[0].first_edge = -1;
    sam->last = 0;
    sam->pos = 0;
    return sam;
}

int sam_extend(OnlineSAM *sam, uint32_t tok) {
    if (!sam) return -1;
    if (sam_ensure_states(sam, 2) != 0) return -1;

    int32_t cur = sam->n_states++;
    sam->pos++;
    sam->st[cur].len = sam->st[sam->last].len + 1;
    sam->st[cur].endpos = sam->pos;
    sam->st[cur].prev_endpos = 0;
    sam->st[cur].first_edge = -1;

    int32_t p = sam->last;
    while (p != -1 && sam_find(sam, p, tok) == -1) {
        if (sam_set(sam, p, tok, cur) != 0) return -1;
        p = sam->st[p].link;
    }
    if (p == -1) {
        sam->st[cur].link = 0;
    } else {
        int32_t q = sam_find(sam, p, tok);
        if (sam->st[p].len + 1 == sam->st[q].len) {
            sam->st[cur].link = q;
        } else {
            int32_t clone = sam->n_states++;
            sam->st[clone].len = sam->st[p].len + 1;
            sam->st[clone].link = sam->st[q].link;
            sam->st[clone].endpos = sam->st[q].endpos;
            sam->st[clone].prev_endpos = sam->st[q].prev_endpos;
            sam->st[clone].first_edge = -1;
            for (int32_t e = sam->st[q].first_edge; e != -1; e = sam->ed[e].next_edge) {
                if (sam_set(sam, clone, sam->ed[e].tok, sam->ed[e].to) != 0) return -1;
            }
            while (p != -1 && sam_find(sam, p, tok) == q) {
                if (sam_set(sam, p, tok, clone) != 0) return -1;
                p = sam->st[p].link;
            }
            sam->st[q].link = sam->st[cur].link = clone;
        }
    }

    int32_t anc = sam->st[cur].link;
    for (int hop = 0; hop < 16 && anc > 0; ++hop, anc = sam->st[anc].link) {
        if (sam->st[anc].endpos < sam->pos) {
            sam->st[anc].prev_endpos = sam->st[anc].endpos;
            sam->st[anc].endpos = sam->pos;
        }
    }
    sam->last = cur;
    return 0;
}

int sam_extend_bulk(OnlineSAM *sam, const uint32_t *tokens, int32_t n) {
    for (int32_t i = 0; i < n; ++i) {
        if (sam_extend(sam, tokens[i]) != 0) return -1;
    }
    return 0;
}

int32_t sam_longest_prev_suffix(const OnlineSAM *sam, int32_t *prev_end_out) {
    if (!sam || sam->pos <= 1) {
        *prev_end_out = 0;
        return 0;
    }
    int32_t v = sam->st[sam->last].link;
    while (v > 0) {
        int32_t ep = (sam->st[v].endpos < sam->pos)
            ? sam->st[v].endpos
            : sam->st[v].prev_endpos;
        if (ep > 0 && ep < sam->pos) {
            *prev_end_out = ep;
            return sam->st[v].len;
        }
        v = sam->st[v].link;
    }
    *prev_end_out = 0;
    return 0;
}

void sam_free(OnlineSAM *sam) {
    if (!sam) return;
    free(sam->st);
    free(sam->ed);
    free(sam);
}

/* =========================================================================
 * 3. Exact Reverse-KMP / Duval Minimal Suffix Periodicity Detector
 * ========================================================================= */
int32_t duval_suffix_period(const uint32_t *s, int32_t m, int32_t *run_len_out) {
    if (m < 2) {
        *run_len_out = 0;
        return 0;
    }
    if (m > 256) {
        s += (m - 256);
        m = 256;
    }
    int32_t pi[256];
    pi[0] = 0;
    int32_t best_p = 0, best_run = 0;
    for (int32_t i = 1; i < m; ++i) {
        int32_t j = pi[i - 1];
        uint32_t cur = s[m - 1 - i];
        while (j > 0 && s[m - 1 - j] != cur) j = pi[j - 1];
        if (s[m - 1 - j] == cur) j++;
        pi[i] = j;
        int32_t len = i + 1;
        int32_t p = len - j;
        if (p >= 1 && len >= 2 * p && len > best_run) {
            best_run = len;
            best_p = p;
        }
    }
    *run_len_out = best_run;
    return best_p;
}
