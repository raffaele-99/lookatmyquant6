/* Zero-dependency C11 Page-Based Multi-Rate Arena + Zero-Copy Lookahead Ring
 * + Priority pthread pread Pool + Lagrange KKT DynQuota for Mistral 5 Nano (`lamq6`).
 *
 * Loaded via ctypes (same zero-dep compilation pattern as `_string_automata.c`).
 * Strictly single-request B=1, Apple Silicon unified memory, bit-exact zero quality loss.
 */

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

#define MAX_LAYERS 32
#define MAX_EXPERTS 512
#define MAX_KEYS (MAX_LAYERS * MAX_EXPERTS)
#define NUM_TIERS 16
#define MAX_RATES 8
#define MAX_JOBS 512
#define MAX_ACTIVE_PER_STEP 256
#define MAX_LA_QUEUE 192
#define KKT_UPDATE_INTERVAL 448 /* ~16 full 28-layer steps */
#define PRED_MAX_RANK 32
#define PRED_MAX_SCAN_K 32
#define PRED_MAX_OBS (12 * PRED_MAX_SCAN_K)

static inline float lamq_f16_to_f32(uint16_t h) {
#if defined(__FLT16_MANT_DIG__)
    _Float16 v;
    memcpy(&v, &h, sizeof(v));
    return (float)v;
#else
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

typedef struct {
    int32_t expert_id;
    int32_t tok_idx;
    float feat[8];
} PredObs;

typedef struct {
    int enabled;
    int32_t rank;
    int32_t top_k;
    int32_t scan_k;
    float *biases;      /* [MAX_LAYERS * MAX_EXPERTS] */
    float *wn_ratio;    /* [MAX_LAYERS * MAX_EXPERTS] */
    uint16_t *bilin_u;  /* [MAX_LAYERS * MAX_EXPERTS * rank] (FP16) */
    uint16_t *bilin_vt; /* [MAX_LAYERS * MAX_EXPERTS * rank] (transposed V, FP16) */
    uint8_t has_bilin[MAX_LAYERS];
    float bilin_scale[MAX_LAYERS];

    double w_init[8];
    double w[8];
    double g2[8];
    double b_layer[MAX_LAYERS];
    double g2_layer[MAX_LAYERS];

    float rec_dec[MAX_LAYERS][MAX_EXPERTS];
    float online_freq[MAX_LAYERS][MAX_EXPERTS];
    int32_t last_ids[MAX_LAYERS][MAX_ACTIVE_PER_STEP];
    int32_t last_n_ids[MAX_LAYERS];

    PredObs *pend_obs[MAX_LAYERS];
    int32_t n_pend_obs[MAX_LAYERS];

    int32_t prep_layer;
    int32_t prep_t_len;
    int prep_is_dsa;
    int32_t prep_n;
    int32_t prep_ids[64];
    float prep_probs[64];

    double theta_t1;
    double theta_tm;
    double kappa_t1;
    double kappa_tm;
    double c_slack_t1_gdp;
    double c_slack_t1_dsa;
    double c_slack_tm_gdp;
    double c_slack_tm_dsa;
    int32_t max_sub_t1;
    int32_t max_sub_tm;
    float log1p_ranks[PRED_MAX_SCAN_K];
} LookaheadPred;

enum SlotState {
    ST_ABSENT = 0,
    ST_HOT = 1,
    ST_RING_LA = 2,
    ST_RING_PINNED = 3,
    ST_FALLBACK_INFLIGHT = 4,
    ST_TRANSIENT = 5
};

/* ABA-free job states:
 *   0 = FREE      (only state submit_job may allocate!)
 *   1 = QUEUED    (in q_prio0 or q_prio1; main thread may CAS 1->4 to cancel)
 *   2 = RUNNING   (worker CAS'd 1->2 and owns pread; worker sets 3 on finish)
 *   3 = DONE      (worker finished; main thread resets 3->0 upon wait/reclaim)
 *   4 = CANCELLED (main thread CAS'd 1->4; worker pops it and resets 4->0!)
 */
enum JobState {
    JOB_FREE = 0,
    JOB_QUEUED = 1,
    JOB_RUNNING = 2,
    JOB_DONE = 3,
    JOB_CANCELLED = 4
};

typedef struct {
    int32_t prev;
    int32_t next;
    uint64_t word_off;
    uint32_t nbytes;
    float freq;
    uint8_t rate_id;
    uint8_t state;
    uint8_t tier;
    uint8_t seen_cnt;
    uint8_t inflight_mark;
    uint8_t pad[3];
    int32_t job_idx;
} ExpertEntry;

typedef struct {
    int fd;
    int64_t file_off;
    void *dst_ptr;
    size_t nbytes;
    struct iovec iov[8];
    int n_iov;
    int32_t key_id;
    int32_t layer_id;
    int priority;          /* 0 = critical P0 fallback, 1 = speculative P1 LA */
    atomic_int state;
    int err;
} IOJob;

typedef struct {
    int32_t head;
    int32_t tail;
    int32_t count;
} TierList;

typedef struct {
    uint64_t *items;
    int32_t cap;
    int32_t top;
} FreeStack;

typedef struct {
    /* Flat L2-resident key table (28 x 512) */
    ExpertEntry entries[MAX_KEYS];
    TierList tiers[NUM_TIERS];

    /* Unified Metal slab geometry */
    uint8_t *slab_base;
    int32_t n_pages;
    uint64_t page_words;
    int32_t max_slots_per_page;
    int8_t *page_rate;         /* [n_pages], -1 if free page */
    int32_t *slot_owner;       /* [n_pages * max_slots_per_page], -1 if free */
    int32_t *free_pages;       /* stack of completely free page indices */
    int32_t n_free_pages;

    /* Per-rate record geometry and free word-offset pools */
    uint32_t rate_bytes[MAX_RATES];
    uint64_t rate_words[MAX_RATES];
    int32_t slots_per_page[MAX_RATES];
    FreeStack free_pools[MAX_RATES];

    /* Capacity and counters */
    uint64_t capacity_bytes;
    uint64_t bypass_headroom;
    uint64_t ring_headroom;
    uint64_t used_bytes;
    uint64_t steps;
    uint64_t miss_since_age;
    uint64_t layer_calls;
    uint64_t hits;
    uint64_t misses;
    uint64_t reads;
    uint64_t transferred;
    uint64_t moves;
    uint64_t la_submitted;
    uint64_t la_hits;
    uint64_t la_wasted;
    uint64_t la_cancelled;
    uint64_t zero_copy_admits;

    /* Per-layer static + KKT DynQuota metadata */
    int num_layers;
    int layer_fds[MAX_LAYERS];       /* UBC cached fd (F_NOCACHE=0) for warm/hot reuse */
    int layer_dir_fds[MAX_LAYERS];   /* Direct fd (F_NOCACHE=1) for bypass/cold-P1 isolation */
    uint8_t layer_is_dsa[MAX_LAYERS];
    int32_t layer_n_experts[MAX_LAYERS];
    uint8_t layer_rates[MAX_LAYERS][MAX_EXPERTS];
    uint32_t layer_sizes[MAX_LAYERS][MAX_EXPERTS];
    int64_t layer_file_offs[MAX_LAYERS][MAX_EXPERTS];
    uint64_t layer_used[MAX_LAYERS];
    double layer_quota[MAX_LAYERS];
    double layer_miss_ewma[MAX_LAYERS];
    double layer_stall_ewma[MAX_LAYERS];
    double layer_weight[MAX_LAYERS];
    int dyn_quota_enabled;
    int last_resolved_layer;

    /* Active per-step tracking */
    int32_t pinned_keys[MAX_ACTIVE_PER_STEP];
    int32_t n_pinned;
    int32_t transient_keys[MAX_ACTIVE_PER_STEP];
    int32_t n_transient;
    int32_t active_la_keys[MAX_LA_QUEUE];
    int32_t n_active_la;
    int32_t cur_inflight_keys[MAX_ACTIVE_PER_STEP];
    int32_t n_cur_inflight;
    int32_t cur_crit_jobs[MAX_ACTIVE_PER_STEP];
    int32_t n_cur_crit_jobs;
    int32_t fb_promote_keys[MAX_ACTIVE_PER_STEP];
    int32_t n_fb_promote;
    int32_t last_fb_count;
    int32_t last_l1_misses;

    /* Persistent priority pthread pread pool */
    int num_workers;
    int dry_run;
    pthread_t workers[16];
    pthread_mutex_t mu;
    pthread_cond_t cv_work;
    pthread_cond_t cv_done;
    int shutdown;

    IOJob jobs[MAX_JOBS];
    int32_t q_prio0[MAX_JOBS];
    int32_t q0_head, q0_tail, q0_cnt;
    int32_t q_prio1[MAX_JOBS];
    int32_t q1_head, q1_tail, q1_cnt;
    int32_t next_job_scan;

    /* Live I/O queue accounting and measured effective service-time EWMA */
    atomic_int pending_p0;
    atomic_int pending_p1;
    atomic_int running_workers;
    int32_t running_p1;
    int32_t max_p1_workers;
    int dual_fd_decode;
    int smooth_overhang;
    double service_ms_ewma;

    /* C11 calibrated OCO-AdaGrad + Bellman-Overhang lookahead predictor */
    LookaheadPred pred;
} FastArenaRing;

/* =========================================================================
 * Tier-LFU Intrusive List Helpers
 * ========================================================================= */

static inline void tier_push_tail(FastArenaRing *a, int t, int32_t k) {
    ExpertEntry *e = &a->entries[k];
    e->tier = (uint8_t)t;
    e->next = -1;
    e->prev = a->tiers[t].tail;
    if (a->tiers[t].tail != -1) {
        a->entries[a->tiers[t].tail].next = k;
    } else {
        a->tiers[t].head = k;
    }
    a->tiers[t].tail = k;
    a->tiers[t].count++;
}

static inline void tier_remove(FastArenaRing *a, int32_t k) {
    ExpertEntry *e = &a->entries[k];
    int t = e->tier;
    if (e->prev != -1) a->entries[e->prev].next = e->next;
    else a->tiers[t].head = e->next;
    if (e->next != -1) a->entries[e->next].prev = e->prev;
    else a->tiers[t].tail = e->prev;
    e->prev = e->next = -1;
    a->tiers[t].count--;
}

static inline int min_occupied_tier(const FastArenaRing *a) {
    for (int t = 0; t < NUM_TIERS; ++t) {
        if (a->tiers[t].count > 0) return t;
    }
    return NUM_TIERS;
}

static void age_tiers(FastArenaRing *a) {
    a->miss_since_age = 0;
    for (int t = 1; t < NUM_TIERS; ++t) {
        int32_t k = a->tiers[t].head;
        while (k != -1) {
            int32_t nxt = a->entries[k].next;
            int base_nt = t >> 1;
            /* 2-timescale Mellin-Dirichlet floor: keep global heavy hitters >= tier 1 */
            int nt = (a->entries[k].freq >= 16.0f && base_nt < 1) ? 1 : base_nt;
            if (nt != t) {
                tier_remove(a, k);
                tier_push_tail(a, nt, k);
            }
            k = nxt;
        }
    }
    for (int i = 0; i < MAX_KEYS; ++i) {
        a->entries[i].seen_cnt >>= 1;
    }
}

static inline void tier_touch(FastArenaRing *a, int32_t k) {
    a->steps++;
    if ((a->steps % 120000ULL) == 0ULL) age_tiers(a);
    ExpertEntry *e = &a->entries[k];
    if (e->seen_cnt < 15) e->seen_cnt++;
    e->freq += 1.0f;
    int old_t = e->tier;
    int new_t = old_t < 15 ? old_t + 1 : 15;
    tier_remove(a, k);
    tier_push_tail(a, new_t, k);
}

static inline uint64_t hot_capacity(const FastArenaRing *a) {
    uint64_t reserve = a->bypass_headroom + a->ring_headroom;
    return (a->capacity_bytes > reserve) ? (a->capacity_bytes - reserve) : 0ULL;
}

static void update_kkt_quotas(FastArenaRing *a) {
    if (!a->dyn_quota_enabled || a->num_layers <= 1) return;
    uint64_t hcap = hot_capacity(a);
    if (hcap == 0) return;
    double raw[MAX_LAYERS];
    double sum_raw = 0.0;
    const double eps = 256.0 * 1024.0; /* 256 KB floor avoids zero-miss collapse */
    double sum_miss = 0.0;
    double sum_stall = 0.0;
    for (int l = 0; l < a->num_layers; ++l) {
        sum_miss += a->layer_miss_ewma[l];
        sum_stall += a->layer_stall_ewma[l];
    }
    bool use_stall = (sum_stall > 0.25 && sum_miss > 1.0);
    double stall_to_bytes = use_stall ? (sum_miss / sum_stall) : 0.0;

    for (int l = 0; l < a->num_layers; ++l) {
        double c_l = a->layer_quota[l] > 1.0 ? a->layer_quota[l] : ((double)hcap / (double)a->num_layers);
        double w_l = a->layer_weight[l] > 0.0 ? a->layer_weight[l] : 1.0;
        /* Overlap-aware effective miss cost: blend measured exposed join_layer stall (65%)
         * with miss bytes (35%) so GDP layers with short GPU overlap get priority over DSA
         * layers whose long mixer already hides most I/O!
         */
        double m_bytes = a->layer_miss_ewma[l];
        double m_eff = use_stall
            ? (0.35 * m_bytes + 0.65 * (a->layer_stall_ewma[l] * stall_to_bytes))
            : m_bytes;
        double m_l = m_eff + eps;
        /* Exact Lagrange KKT fixed point (beta = 1): C_new ~ sqrt(w_l * m_l * C_l) */
        raw[l] = sqrt(w_l * m_l * c_l);
        sum_raw += raw[l];
    }
    if (sum_raw <= 0.0) return;
    double mean_q = (double)hcap / (double)a->num_layers;
    double lo = 0.35 * mean_q;
    double hi = 2.25 * mean_q;
    double sum_clamped = 0.0;
    for (int l = 0; l < a->num_layers; ++l) {
        double q = ((double)hcap) * (raw[l] / sum_raw);
        if (q < lo) q = lo;
        if (q > hi) q = hi;
        raw[l] = q;
        sum_clamped += q;
    }
    if (sum_clamped > 0.0) {
        double scale = (double)hcap / sum_clamped;
        for (int l = 0; l < a->num_layers; ++l) {
            a->layer_quota[l] = raw[l] * scale;
        }
    }
}

/* DynQuota-guided Tier-LFU victim selection:
 * Pass 1: within [min_t .. min_t + 2], pick coldest non-inflight entry from an over-quota layer.
 * Pass 2: fallback to global coldest non-inflight entry across tiers 0..15.
 */
static int32_t tier_pop_victim(FastArenaRing *a) {
    if (a->dyn_quota_enabled && a->num_layers > 1) {
        int min_t = min_occupied_tier(a);
        int max_t = (min_t + 2 < NUM_TIERS) ? (min_t + 2) : (NUM_TIERS - 1);
        for (int t = min_t; t <= max_t; ++t) {
            int32_t k = a->tiers[t].head;
            while (k != -1) {
                if (!a->entries[k].inflight_mark) {
                    int lyr = k / MAX_EXPERTS;
                    if ((double)a->layer_used[lyr] > a->layer_quota[lyr]) {
                        tier_remove(a, k);
                        return k;
                    }
                }
                k = a->entries[k].next;
            }
        }
    }
    for (int t = 0; t < NUM_TIERS; ++t) {
        int32_t k = a->tiers[t].head;
        while (k != -1) {
            if (!a->entries[k].inflight_mark) {
                tier_remove(a, k);
                return k;
            }
            k = a->entries[k].next;
        }
    }
    return -1;
}

/* =========================================================================
 * Multi-Rate Page & Slot Allocator (100% Race-Free Page Reclamation)
 * ========================================================================= */

static inline int32_t slot_idx_of(const FastArenaRing *a, uint64_t woff, uint8_t r, int32_t *out_pg) {
    int32_t pg = (int32_t)(woff / a->page_words);
    uint64_t rem = woff - (uint64_t)pg * a->page_words;
    *out_pg = pg;
    return (int32_t)(rem / a->rate_words[r]);
}

static inline void set_slot_owner(FastArenaRing *a, uint64_t woff, uint8_t r, int32_t owner_k) {
    int32_t pg = 0;
    int32_t s = slot_idx_of(a, woff, r, &pg);
    a->slot_owner[(size_t)pg * (size_t)a->max_slots_per_page + (size_t)s] = owner_k;
}

static inline int free_push(FastArenaRing *a, uint8_t r, uint64_t woff) {
    FreeStack *fs = &a->free_pools[r];
    if (fs->top >= fs->cap) {
        int32_t ncap = fs->cap ? fs->cap * 2 : 256;
        uint64_t *ni = (uint64_t *)realloc(fs->items, (size_t)ncap * sizeof(uint64_t));
        if (!ni) return -1;
        fs->items = ni;
        fs->cap = ncap;
    }
    set_slot_owner(a, woff, r, -1);
    fs->items[fs->top++] = woff;
    return 0;
}

static inline int free_pop(FastArenaRing *a, uint8_t r, uint64_t *out_woff, int32_t owner_k) {
    FreeStack *fs = &a->free_pools[r];
    if (fs->top <= 0) return -1;
    uint64_t woff = fs->items[--fs->top];
    set_slot_owner(a, woff, r, owner_k);
    *out_woff = woff;
    return 0;
}

static int allocate_free_page_for_rate(FastArenaRing *a, uint8_t need_rate) {
    if (a->n_free_pages <= 0) return -1;
    int32_t spp = a->slots_per_page[need_rate];
    if (spp <= 0) return -1;
    int32_t pg = a->free_pages[--a->n_free_pages];
    a->page_rate[pg] = (int8_t)need_rate;
    uint64_t base_w = (uint64_t)pg * a->page_words;
    uint64_t rw = a->rate_words[need_rate];
    for (int32_t s = 0; s < spp; ++s) {
        free_push(a, need_rate, base_w + (uint64_t)s * rw);
    }
    return 0;
}

/* Reclaim one quiescent page from another rate `r_src != need_rate` by relocating
 * its (few) ST_HOT non-inflight entries into other free slots of `r_src`.
 * NEVER touches a page containing any inflight, IO-busy, LA, pinned, or transient slot!
 */
static int reclaim_page_for_rate(FastArenaRing *a, uint8_t need_rate) {
    int32_t need_spp = a->slots_per_page[need_rate];
    if (need_spp <= 0) return -1;

    int best_r = -1;
    int32_t best_pg = -1;
    int32_t best_occ = 0x7FFFFFFF;

    for (int r = 0; r < MAX_RATES; ++r) {
        if (r == (int)need_rate || a->rate_bytes[r] == 0) continue;
        int32_t spp = a->slots_per_page[r];
        if (spp <= 0 || a->free_pools[r].top < spp) continue;

        for (int32_t pg = 0; pg < a->n_pages; ++pg) {
            if (a->page_rate[pg] != (int8_t)r) continue;
            const int32_t *owners = &a->slot_owner[(size_t)pg * (size_t)a->max_slots_per_page];
            int32_t occ = 0;
            bool quiescent = true;
            for (int32_t s = 0; s < spp; ++s) {
                int32_t k = owners[s];
                if (k < 0) continue;
                const ExpertEntry *ent = &a->entries[k];
                if (ent->state != ST_HOT || ent->inflight_mark != 0 || ent->job_idx >= 0) {
                    quiescent = false;
                    break;
                }
                occ++;
            }
            if (!quiescent) continue;
            if (occ < best_occ) {
                best_occ = occ;
                best_r = r;
                best_pg = pg;
                if (occ == 0) break;
            }
        }
        if (best_occ == 0) break;
    }

    if (best_pg < 0 || best_r < 0) return -1;

    int32_t spp = a->slots_per_page[best_r];
    uint64_t pg_start = (uint64_t)best_pg * a->page_words;
    uint64_t pg_end = pg_start + a->page_words;

    /* Filter out free slots belonging to `best_pg` from `free_pools[best_r]` */
    FreeStack *fs = &a->free_pools[best_r];
    int32_t write_i = 0;
    for (int32_t i = 0; i < fs->top; ++i) {
        uint64_t w = fs->items[i];
        if (w >= pg_start && w < pg_end) continue;
        fs->items[write_i++] = w;
    }
    fs->top = write_i;

    /* Relocate the `best_occ` quiescent ST_HOT entries off `best_pg` */
    int32_t *owners = &a->slot_owner[(size_t)best_pg * (size_t)a->max_slots_per_page];
    uint32_t rec_bytes = a->rate_bytes[best_r];
    for (int32_t s = 0; s < spp; ++s) {
        int32_t k = owners[s];
        if (k < 0) continue;
        uint64_t dst_woff = 0;
        if (free_pop(a, (uint8_t)best_r, &dst_woff, k) != 0) {
            return -1; /* unreachable because free_pools[best_r].top >= spp >= occ + free_on_pg */
        }
        ExpertEntry *ent = &a->entries[k];
        if (a->slab_base != NULL) {
            memcpy(a->slab_base + dst_woff * 4ULL, a->slab_base + ent->word_off * 4ULL, rec_bytes);
        }
        ent->word_off = dst_woff;
        owners[s] = -1;
        a->moves++;
    }

    /* Re-partition `best_pg` for `need_rate` */
    a->page_rate[best_pg] = (int8_t)need_rate;
    for (int32_t s = 0; s < a->max_slots_per_page; ++s) {
        owners[s] = -1;
    }
    uint64_t rw = a->rate_words[need_rate];
    for (int32_t s = 0; s < need_spp; ++s) {
        free_push(a, need_rate, pg_start + (uint64_t)s * rw);
    }
    return 0;
}

static int evict_one_hot(FastArenaRing *a) {
    int32_t vic = tier_pop_victim(a);
    if (vic < 0) return -1;
    ExpertEntry *ve = &a->entries[vic];
    ve->state = ST_ABSENT;
    a->used_bytes -= ve->nbytes;
    a->layer_used[vic / MAX_EXPERTS] -= ve->nbytes;
    free_push(a, ve->rate_id, ve->word_off);
    return 0;
}

/* Ensure `used_bytes + need_bytes <= hot_cap` (does NOT pop a slot). */
static int ensure_hot_budget(FastArenaRing *a, uint64_t need_bytes, uint64_t hcap) {
    while (a->used_bytes + need_bytes > hcap) {
        if (evict_one_hot(a) != 0) return -1;
    }
    return 0;
}

/* Obtain a slot of `need_rate` (allocating free page, reclaiming quiescent page, or evicting). */
static int acquire_slot(FastArenaRing *a, uint8_t need_rate, uint64_t *out_woff, int32_t owner_k, bool allow_evict) {
    if (free_pop(a, need_rate, out_woff, owner_k) == 0) return 0;
    if (allocate_free_page_for_rate(a, need_rate) == 0) {
        return free_pop(a, need_rate, out_woff, owner_k);
    }
    if (reclaim_page_for_rate(a, need_rate) == 0) {
        return free_pop(a, need_rate, out_woff, owner_k);
    }
    if (!allow_evict) return -1;
    for (int guard = 0; guard < MAX_KEYS; ++guard) {
        if (evict_one_hot(a) != 0) break;
        if (free_pop(a, need_rate, out_woff, owner_k) == 0) return 0;
        if (reclaim_page_for_rate(a, need_rate) == 0) {
            return free_pop(a, need_rate, out_woff, owner_k);
        }
    }
    return -1;
}

/* =========================================================================
 * Priority Persistent pthread pread Pool (ABA-Free Job State Machine)
 * ========================================================================= */

static void *worker_main(void *arg) {
    FastArenaRing *a = (FastArenaRing *)arg;
    for (;;) {
        pthread_mutex_lock(&a->mu);
        while (!a->shutdown
               && a->q0_cnt == 0
               && (a->q1_cnt == 0 || a->running_p1 >= a->max_p1_workers)) {
            pthread_cond_wait(&a->cv_work, &a->mu);
        }
        if (a->shutdown && a->q0_cnt == 0 && a->q1_cnt == 0) {
            pthread_mutex_unlock(&a->mu);
            break;
        }
        int32_t jid = -1;
        bool popped_p1 = false;
        if (a->q0_cnt > 0) {
            jid = a->q_prio0[a->q0_head];
            a->q0_head = (a->q0_head + 1) % MAX_JOBS;
            a->q0_cnt--;
        } else if (a->q1_cnt > 0 && a->running_p1 < a->max_p1_workers) {
            jid = a->q_prio1[a->q1_head];
            a->q1_head = (a->q1_head + 1) % MAX_JOBS;
            a->q1_cnt--;
            a->running_p1++;
            popped_p1 = true;
        }
        pthread_mutex_unlock(&a->mu);
        if (jid < 0) continue;

        IOJob *job = &a->jobs[jid];
        int expected = JOB_QUEUED;
        if (!atomic_compare_exchange_strong_explicit(
                &job->state, &expected, JOB_RUNNING, memory_order_acq_rel, memory_order_acquire)) {
            /* Cancelled by main thread before pread started -> recycle slot ABA-free! */
            atomic_store_explicit(&job->state, JOB_FREE, memory_order_release);
            if (popped_p1) {
                pthread_mutex_lock(&a->mu);
                a->running_p1--;
                if (a->q1_cnt > 0) pthread_cond_signal(&a->cv_work);
                pthread_mutex_unlock(&a->mu);
            }
            continue;
        }
        atomic_fetch_add_explicit(&a->running_workers, 1, memory_order_acq_rel);
        struct timespec ts0, ts1;
        bool timed = (!a->dry_run && job->fd >= 0 && (job->dst_ptr != NULL || job->n_iov > 0));
        if (timed) clock_gettime(CLOCK_MONOTONIC, &ts0);
        if (timed) {
            if (job->n_iov > 0) {
                /* Coalesced contiguous file run into multiple non-contiguous arena slots via single preadv! */
                struct iovec cur_iov[8];
                int cur_n = job->n_iov;
                memcpy(cur_iov, job->iov, (size_t)cur_n * sizeof(struct iovec));
                int idx = 0;
                size_t pos = 0;
                while (pos < job->nbytes && idx < cur_n) {
                    ssize_t n = preadv(job->fd, &cur_iov[idx], cur_n - idx, job->file_off + (int64_t)pos);
                    if (n < 0) {
                        if (errno == EINTR) continue;
                        job->err = errno;
                        break;
                    }
                    if (n == 0) {
                        job->err = EIO;
                        break;
                    }
                    size_t rem = (size_t)n;
                    pos += rem;
                    while (idx < cur_n && rem > 0) {
                        if (rem >= cur_iov[idx].iov_len) {
                            rem -= cur_iov[idx].iov_len;
                            idx++;
                        } else {
                            cur_iov[idx].iov_base = (uint8_t *)cur_iov[idx].iov_base + rem;
                            cur_iov[idx].iov_len -= rem;
                            rem = 0;
                        }
                    }
                }
            } else {
                uint8_t *dst = (uint8_t *)job->dst_ptr;
                size_t pos = 0;
                while (pos < job->nbytes) {
                    size_t chunk = job->nbytes - pos;
                    if (chunk > (64U << 20)) chunk = (64U << 20);
                    ssize_t n = pread(job->fd, dst + pos, chunk, job->file_off + (int64_t)pos);
                    if (n < 0) {
                        if (errno == EINTR) continue;
                        job->err = errno;
                        break;
                    }
                    if (n == 0) {
                        job->err = EIO;
                        break;
                    }
                    pos += (size_t)n;
                }
            }
            clock_gettime(CLOCK_MONOTONIC, &ts1);
        }
        int rw_before = atomic_fetch_sub_explicit(&a->running_workers, 1, memory_order_acq_rel);
        pthread_mutex_lock(&a->mu);
        if (popped_p1) {
            a->running_p1--;
            if (a->q1_cnt > 0 && a->running_p1 < a->max_p1_workers) {
                pthread_cond_signal(&a->cv_work);
            }
        }
        if (timed && job->err == 0) {
            double dt_ms = (double)(ts1.tv_sec - ts0.tv_sec) * 1e3
                         + (double)(ts1.tv_nsec - ts0.tv_nsec) * 1e-6;
            double eff_ms = dt_ms / (double)(rw_before > 0 ? rw_before : 1);
            if (eff_ms < 0.04) eff_ms = 0.04;
            if (eff_ms > 2.0) eff_ms = 2.0;
            a->service_ms_ewma = 0.88 * a->service_ms_ewma + 0.12 * eff_ms;
        }
        if (job->priority == 0) {
            atomic_fetch_sub_explicit(&a->pending_p0, 1, memory_order_acq_rel);
        } else {
            atomic_fetch_sub_explicit(&a->pending_p1, 1, memory_order_acq_rel);
        }
        atomic_store_explicit(&job->state, JOB_DONE, memory_order_release);
        pthread_cond_broadcast(&a->cv_done);
        pthread_mutex_unlock(&a->mu);
    }
    return NULL;
}

/* ABA-free promotion of a confirmed queued P1 lookahead job into P0 critical queue. */
static void promote_job_to_p0(FastArenaRing *a, int32_t jid) {
    if (jid < 0) return;
    pthread_mutex_lock(&a->mu);
    if (atomic_load_explicit(&a->jobs[jid].state, memory_order_acquire) == JOB_QUEUED
        && a->jobs[jid].priority != 0
        && a->q1_cnt > 0) {
        int32_t found = -1;
        for (int32_t idx = 0; idx < a->q1_cnt; ++idx) {
            int32_t pos = (a->q1_head + idx) % MAX_JOBS;
            if (a->q_prio1[pos] == jid) {
                found = idx;
                break;
            }
        }
        if (found >= 0) {
            for (int32_t idx = found; idx < a->q1_cnt - 1; ++idx) {
                int32_t dst = (a->q1_head + idx) % MAX_JOBS;
                int32_t src = (a->q1_head + idx + 1) % MAX_JOBS;
                a->q_prio1[dst] = a->q_prio1[src];
            }
            a->q1_cnt--;
            a->q1_tail = (a->q1_head + a->q1_cnt) % MAX_JOBS;
            a->jobs[jid].priority = 0;
            atomic_fetch_sub_explicit(&a->pending_p1, 1, memory_order_acq_rel);
            atomic_fetch_add_explicit(&a->pending_p0, 1, memory_order_acq_rel);
            a->q_prio0[a->q0_tail] = jid;
            a->q0_tail = (a->q0_tail + 1) % MAX_JOBS;
            a->q0_cnt++;
            pthread_cond_signal(&a->cv_work);
        }
    }
    pthread_mutex_unlock(&a->mu);
}

static int32_t submit_job(
    FastArenaRing *a,
    int fd,
    int64_t foff,
    void *dst,
    size_t nbytes,
    int32_t key_id,
    int32_t layer_id,
    int prio
) {
    pthread_mutex_lock(&a->mu);
    int32_t jid = -1;
    for (int k = 0; k < MAX_JOBS; ++k) {
        int32_t cand = (a->next_job_scan + k) % MAX_JOBS;
        if (atomic_load_explicit(&a->jobs[cand].state, memory_order_acquire) == JOB_FREE) {
            jid = cand;
            a->next_job_scan = (cand + 1) % MAX_JOBS;
            break;
        }
    }
    if (jid < 0) {
        pthread_mutex_unlock(&a->mu);
        return -1;
    }
    IOJob *job = &a->jobs[jid];
    job->fd = fd;
    job->file_off = foff;
    job->dst_ptr = dst;
    job->nbytes = nbytes;
    job->n_iov = 0;
    job->key_id = key_id;
    job->layer_id = layer_id;
    job->priority = prio;
    job->err = 0;
    atomic_store_explicit(&job->state, JOB_QUEUED, memory_order_release);
    if (prio == 0) {
        atomic_fetch_add_explicit(&a->pending_p0, 1, memory_order_acq_rel);
        a->q_prio0[a->q0_tail] = jid;
        a->q0_tail = (a->q0_tail + 1) % MAX_JOBS;
        a->q0_cnt++;
    } else {
        atomic_fetch_add_explicit(&a->pending_p1, 1, memory_order_acq_rel);
        a->q_prio1[a->q1_tail] = jid;
        a->q1_tail = (a->q1_tail + 1) % MAX_JOBS;
        a->q1_cnt++;
    }
    pthread_cond_signal(&a->cv_work);
    pthread_mutex_unlock(&a->mu);
    return jid;
}

static int32_t submit_job_iov(
    FastArenaRing *a,
    int fd,
    int64_t foff,
    const struct iovec *iov,
    int n_iov,
    size_t total_bytes,
    int32_t key_id,
    int32_t layer_id,
    int prio
) {
    if (n_iov <= 1) {
        return submit_job(a, fd, foff, (n_iov == 1) ? iov[0].iov_base : NULL, total_bytes, key_id, layer_id, prio);
    }
    pthread_mutex_lock(&a->mu);
    int32_t jid = -1;
    for (int k = 0; k < MAX_JOBS; ++k) {
        int32_t cand = (a->next_job_scan + k) % MAX_JOBS;
        if (atomic_load_explicit(&a->jobs[cand].state, memory_order_acquire) == JOB_FREE) {
            jid = cand;
            a->next_job_scan = (cand + 1) % MAX_JOBS;
            break;
        }
    }
    if (jid < 0) {
        pthread_mutex_unlock(&a->mu);
        return -1;
    }
    IOJob *job = &a->jobs[jid];
    job->fd = fd;
    job->file_off = foff;
    job->dst_ptr = NULL;
    job->nbytes = total_bytes;
    job->n_iov = n_iov;
    memcpy(job->iov, iov, (size_t)n_iov * sizeof(struct iovec));
    job->key_id = key_id;
    job->layer_id = layer_id;
    job->priority = prio;
    job->err = 0;
    atomic_store_explicit(&job->state, JOB_QUEUED, memory_order_release);
    if (prio == 0) {
        atomic_fetch_add_explicit(&a->pending_p0, 1, memory_order_acq_rel);
        a->q_prio0[a->q0_tail] = jid;
        a->q0_tail = (a->q0_tail + 1) % MAX_JOBS;
        a->q0_cnt++;
    } else {
        atomic_fetch_add_explicit(&a->pending_p1, 1, memory_order_acq_rel);
        a->q_prio1[a->q1_tail] = jid;
        a->q1_tail = (a->q1_tail + 1) % MAX_JOBS;
        a->q1_cnt++;
    }
    pthread_cond_signal(&a->cv_work);
    pthread_mutex_unlock(&a->mu);
    return jid;
}

static int wait_job(FastArenaRing *a, int32_t jid) {
    if (jid < 0) return 0;
    IOJob *job = &a->jobs[jid];
    int st = atomic_load_explicit(&job->state, memory_order_acquire);
    if (st != JOB_DONE) {
        pthread_mutex_lock(&a->mu);
        while ((st = atomic_load_explicit(&job->state, memory_order_acquire)) != JOB_DONE) {
            if (st == JOB_FREE || st == JOB_CANCELLED) break;
            pthread_cond_wait(&a->cv_done, &a->mu);
        }
        pthread_mutex_unlock(&a->mu);
    }
    int err = job->err;
    if (st == JOB_DONE) {
        atomic_store_explicit(&job->state, JOB_FREE, memory_order_release);
    }
    return err;
}

static void drain_all_la_jobs(FastArenaRing *a) {
    for (int32_t i = 0; i < a->n_active_la; ++i) {
        int32_t k = a->active_la_keys[i];
        ExpertEntry *ent = &a->entries[k];
        if (ent->state != ST_RING_LA) continue;
        int32_t jid = ent->job_idx;
        if (jid >= 0) {
            int expected = JOB_QUEUED;
            if (atomic_compare_exchange_strong_explicit(
                    &a->jobs[jid].state, &expected, JOB_CANCELLED, memory_order_acq_rel, memory_order_acquire)) {
                atomic_fetch_sub_explicit(&a->pending_p1, 1, memory_order_acq_rel);
                a->la_cancelled++;
            } else {
                wait_job(a, jid);
                a->la_wasted++;
            }
            ent->job_idx = -1;
        }
        ent->state = ST_ABSENT;
        free_push(a, ent->rate_id, ent->word_off);
    }
    a->n_active_la = 0;
}

/* =========================================================================
 * Zero-Copy Retirement & Layer Resolution
 * ========================================================================= */

static void retire_previous_layer(FastArenaRing *a, int cur_layer) {
    uint64_t hcap = hot_capacity(a);

    /* 1. Clear previous inflight marks */
    for (int32_t i = 0; i < a->n_cur_inflight; ++i) {
        a->entries[a->cur_inflight_keys[i]].inflight_mark = 0;
    }
    a->n_cur_inflight = 0;

    /* 2. Release previous transient bypass slots */
    for (int32_t i = 0; i < a->n_transient; ++i) {
        int32_t k = a->transient_keys[i];
        ExpertEntry *ent = &a->entries[k];
        if (ent->state == ST_TRANSIENT) {
            ent->state = ST_ABSENT;
            free_push(a, ent->rate_id, ent->word_off);
        }
    }
    a->n_transient = 0;

    /* 3. ZERO-COPY Confirmed-Hit Tier-LFU Admission of previous layer's pinned LA hits */
    for (int32_t i = 0; i < a->n_pinned; ++i) {
        int32_t k = a->pinned_keys[i];
        ExpertEntry *ent = &a->entries[k];
        if (ent->state != ST_RING_PINNED) continue;
        uint8_t sc = ent->seen_cnt < 15 ? (uint8_t)(ent->seen_cnt + 1) : 15;
        ent->seen_cnt = sc;
        ent->freq += 1.0f;
        int min_b = min_occupied_tier(a);
        bool bypass = (a->bypass_headroom > 0 && a->used_bytes + ent->nbytes > hcap && min_b >= 1 && sc <= min_b);
        if (!bypass && hcap >= ent->nbytes && ensure_hot_budget(a, ent->nbytes, hcap) == 0) {
            /* Zero bytes copied: we ALREADY own ent->word_off! */
            ent->state = ST_HOT;
            tier_push_tail(a, sc, k);
            a->used_bytes += ent->nbytes;
            a->layer_used[k / MAX_EXPERTS] += ent->nbytes;
            a->zero_copy_admits++;
        } else {
            ent->state = ST_ABSENT;
            free_push(a, ent->rate_id, ent->word_off);
        }
    }
    a->n_pinned = 0;

    /* 4. Cancel queued stale LA jobs atomically; defer running ones (NEVER block P0!) */
    int32_t keep_n = 0;
    for (int32_t i = 0; i < a->n_active_la; ++i) {
        int32_t k = a->active_la_keys[i];
        int lyr = k / MAX_EXPERTS;
        ExpertEntry *ent = &a->entries[k];
        if (ent->state != ST_RING_LA) continue;
        if (lyr == cur_layer) {
            a->active_la_keys[keep_n++] = k;
            continue;
        }
        int32_t jid = ent->job_idx;
        if (jid >= 0) {
            int expected = JOB_QUEUED;
            if (atomic_compare_exchange_strong_explicit(
                    &a->jobs[jid].state, &expected, JOB_CANCELLED, memory_order_acq_rel, memory_order_acquire)) {
                atomic_fetch_sub_explicit(&a->pending_p1, 1, memory_order_acq_rel);
                a->la_cancelled++;
                ent->job_idx = -1;
                ent->state = ST_ABSENT;
                free_push(a, ent->rate_id, ent->word_off);
                continue;
            }
            int st = atomic_load_explicit(&a->jobs[jid].state, memory_order_acquire);
            if (st == JOB_DONE) {
                atomic_store_explicit(&a->jobs[jid].state, JOB_FREE, memory_order_release);
                ent->job_idx = -1;
                ent->state = ST_ABSENT;
                a->la_wasted++;
                free_push(a, ent->rate_id, ent->word_off);
            } else {
                /* Still running inside OS pread: defer reclaim to next layer! */
                a->active_la_keys[keep_n++] = k;
            }
        } else {
            ent->state = ST_ABSENT;
            a->la_wasted++;
            free_push(a, ent->rate_id, ent->word_off);
        }
    }
    a->n_active_la = keep_n;
}

/* =========================================================================
 * Public ctypes API
 * ========================================================================= */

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
) {
    if (n_pages <= 0 || page_words == 0 || max_slots_per_page <= 0) return NULL;
    FastArenaRing *a = (FastArenaRing *)calloc(1, sizeof(FastArenaRing));
    if (!a) return NULL;
    a->capacity_bytes = capacity_bytes;
    a->bypass_headroom = bypass_headroom;
    a->ring_headroom = ring_headroom;
    a->slab_base = (uint8_t *)slab_base;
    a->n_pages = n_pages;
    a->page_words = page_words;
    a->max_slots_per_page = max_slots_per_page;
    a->dyn_quota_enabled = dyn_quota_enabled;
    a->dry_run = dry_run;
    a->num_workers = (num_workers < 1) ? 1 : ((num_workers > 16) ? 16 : num_workers);

    a->page_rate = (int8_t *)malloc((size_t)n_pages * sizeof(int8_t));
    a->slot_owner = (int32_t *)malloc((size_t)n_pages * (size_t)max_slots_per_page * sizeof(int32_t));
    a->free_pages = (int32_t *)malloc((size_t)n_pages * sizeof(int32_t));
    if (!a->page_rate || !a->slot_owner || !a->free_pages) {
        free(a->page_rate);
        free(a->slot_owner);
        free(a->free_pages);
        free(a);
        return NULL;
    }
    memset(a->page_rate, -1, (size_t)n_pages);
    for (size_t i = 0; i < (size_t)n_pages * (size_t)max_slots_per_page; ++i) {
        a->slot_owner[i] = -1;
    }
    for (int t = 0; t < NUM_TIERS; ++t) {
        a->tiers[t].head = a->tiers[t].tail = -1;
        a->tiers[t].count = 0;
    }
    for (int i = 0; i < MAX_KEYS; ++i) {
        a->entries[i].prev = a->entries[i].next = -1;
        a->entries[i].job_idx = -1;
    }
    for (int j = 0; j < MAX_JOBS; ++j) {
        atomic_init(&a->jobs[j].state, JOB_FREE);
    }
    atomic_init(&a->pending_p0, 0);
    atomic_init(&a->pending_p1, 0);
    atomic_init(&a->running_workers, 0);
    a->running_p1 = 0;
    a->max_p1_workers = a->num_workers;
    a->dual_fd_decode = 0;
    a->smooth_overhang = 0;
    a->service_ms_ewma = 0.55;
    a->last_resolved_layer = -1;
    a->pred.prep_layer = -1;

    pthread_mutex_init(&a->mu, NULL);
    pthread_cond_init(&a->cv_work, NULL);
    pthread_cond_init(&a->cv_done, NULL);
    for (int w = 0; w < a->num_workers; ++w) {
        pthread_create(&a->workers[w], NULL, worker_main, a);
    }
    return a;
}

/* Forward declaration for arena_destroy */
int arena_join_layer(FastArenaRing *a);

void arena_destroy(FastArenaRing *a) {
    if (!a) return;
    arena_join_layer(a);
    drain_all_la_jobs(a);
    pthread_mutex_lock(&a->mu);
    a->shutdown = 1;
    pthread_cond_broadcast(&a->cv_work);
    pthread_mutex_unlock(&a->mu);
    for (int w = 0; w < a->num_workers; ++w) {
        pthread_join(a->workers[w], NULL);
    }
    pthread_mutex_destroy(&a->mu);
    pthread_cond_destroy(&a->cv_work);
    pthread_cond_destroy(&a->cv_done);
    for (int r = 0; r < MAX_RATES; ++r) free(a->free_pools[r].items);
    free(a->pred.biases);
    free(a->pred.wn_ratio);
    free(a->pred.bilin_u);
    free(a->pred.bilin_vt);
    for (int l = 0; l < MAX_LAYERS; ++l) free(a->pred.pend_obs[l]);
    free(a->page_rate);
    free(a->slot_owner);
    free(a->free_pages);
    free(a);
}

void arena_set_rate_spec(FastArenaRing *a, int rate_id, uint32_t rec_bytes) {
    if (rate_id < 0 || rate_id >= MAX_RATES || rec_bytes == 0 || (rec_bytes % 4U) != 0U) return;
    a->rate_bytes[rate_id] = rec_bytes;
    a->rate_words[rate_id] = (uint64_t)(rec_bytes / 4U);
    a->slots_per_page[rate_id] = (int32_t)(a->page_words / a->rate_words[rate_id]);
}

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
) {
    if (layer_idx < 0 || layer_idx >= MAX_LAYERS || n_experts <= 0 || n_experts > MAX_EXPERTS) return;
    if (layer_idx + 1 > a->num_layers) a->num_layers = layer_idx + 1;
    a->layer_fds[layer_idx] = fd;
    a->layer_dir_fds[layer_idx] = fd;
    a->layer_is_dsa[layer_idx] = 0;
    a->layer_n_experts[layer_idx] = n_experts;
    memcpy(a->layer_rates[layer_idx], rates, (size_t)n_experts);
    memcpy(a->layer_sizes[layer_idx], sizes, (size_t)n_experts * sizeof(uint32_t));
    memcpy(a->layer_file_offs[layer_idx], file_offs, (size_t)n_experts * sizeof(int64_t));
    a->layer_quota[layer_idx] = init_quota;
    a->layer_weight[layer_idx] = weight > 0.0 ? weight : 1.0;
    a->layer_miss_ewma[layer_idx] = 0.0;
    a->layer_stall_ewma[layer_idx] = 0.0;
}

void arena_configure_layer_dual_fd(FastArenaRing *a, int layer_idx, int fd_dir, int is_dsa) {
    if (!a || layer_idx < 0 || layer_idx >= MAX_LAYERS) return;
    if (fd_dir >= 0) a->layer_dir_fds[layer_idx] = fd_dir;
    a->layer_is_dsa[layer_idx] = is_dsa ? 1 : 0;
}

void arena_set_io_policy(FastArenaRing *a, int max_p1_workers, int dual_fd_decode, int smooth_overhang) {
    if (!a) return;
    if (max_p1_workers < 1) max_p1_workers = 1;
    if (max_p1_workers > a->num_workers) max_p1_workers = a->num_workers;
    pthread_mutex_lock(&a->mu);
    a->max_p1_workers = max_p1_workers;
    a->dual_fd_decode = dual_fd_decode ? 1 : 0;
    a->smooth_overhang = smooth_overhang ? 1 : 0;
    pthread_cond_broadcast(&a->cv_work);
    pthread_mutex_unlock(&a->mu);
}

void arena_import_layer_freq(FastArenaRing *a, int layer_idx, const float *freqs, int32_t count) {
    if (!a || layer_idx < 0 || layer_idx >= MAX_LAYERS || !freqs || count <= 0) return;
    int32_t ne = a->layer_n_experts[layer_idx];
    if (count > ne) count = ne;
    int32_t base = layer_idx * MAX_EXPERTS;
    for (int32_t e = 0; e < count; ++e) {
        if (freqs[e] > a->entries[base + e].freq) {
            a->entries[base + e].freq = freqs[e];
        }
    }
}

void arena_import_free_pages(FastArenaRing *a, const int32_t *pages, int32_t count) {
    for (int32_t i = 0; i < count; ++i) {
        int32_t pg = pages[i];
        if (pg >= 0 && pg < a->n_pages) {
            a->page_rate[pg] = -1;
            a->free_pages[a->n_free_pages++] = pg;
        }
    }
}

void arena_import_free_slots(FastArenaRing *a, int rate_id, const uint64_t *word_offs, int32_t count) {
    if (rate_id < 0 || rate_id >= MAX_RATES || a->rate_words[rate_id] == 0) return;
    for (int32_t i = 0; i < count; ++i) {
        uint64_t woff = word_offs[i];
        int32_t pg = (int32_t)(woff / a->page_words);
        if (pg >= 0 && pg < a->n_pages) {
            a->page_rate[pg] = (int8_t)rate_id;
            free_push(a, (uint8_t)rate_id, woff);
        }
    }
}

/* Import hot entries in tier-order (oldest/coldest first -> newest/hottest last within each tier). */
void arena_import_hot(
    FastArenaRing *a,
    const int32_t *layer_idxs,
    const int32_t *expert_idxs,
    const uint64_t *word_offs,
    const uint8_t *tiers,
    const uint8_t *seen_cnts,
    const float *freqs,
    int32_t count
) {
    for (int32_t i = 0; i < count; ++i) {
        int lyr = layer_idxs[i];
        int e = expert_idxs[i];
        if (lyr < 0 || lyr >= MAX_LAYERS || e < 0 || e >= MAX_EXPERTS) continue;
        int32_t k = lyr * MAX_EXPERTS + e;
        uint8_t r = a->layer_rates[lyr][e];
        uint32_t sz = a->layer_sizes[lyr][e];
        uint64_t woff = word_offs[i];
        int32_t pg = (int32_t)(woff / a->page_words);
        a->page_rate[pg] = (int8_t)r;
        set_slot_owner(a, woff, r, k);
        ExpertEntry *ent = &a->entries[k];
        ent->word_off = woff;
        ent->nbytes = sz;
        ent->rate_id = r;
        ent->state = ST_HOT;
        ent->seen_cnt = seen_cnts[i] < 15 ? seen_cnts[i] : 15;
        ent->freq = freqs[i];
        ent->job_idx = -1;
        int t = tiers[i] < NUM_TIERS ? tiers[i] : (NUM_TIERS - 1);
        tier_push_tail(a, t, k);
        a->used_bytes += sz;
        a->layer_used[lyr] += sz;
    }
    /* Ensure hot_cap headroom is respected at startup (evict coldest tail if needed) */
    uint64_t hcap = hot_capacity(a);
    ensure_hot_budget(a, 0, hcap);
}

static inline double pred_sigmoid(double x) {
    if (x < -25.0) x = -25.0;
    if (x > 25.0) x = 25.0;
    return 1.0 / (1.0 + exp(-x));
}

/* Per-token calibrated OCO-AdaGrad truth update (eliminates block-union double counting). */
static void pred_observe_truth(
    FastArenaRing *a,
    int layer_idx,
    const int32_t *ids,
    int32_t n_routes,
    const int32_t *uniq_e,
    int32_t n_uniq
) {
    LookaheadPred *pr = &a->pred;
    if (!pr->enabled || layer_idx < 0 || layer_idx >= MAX_LAYERS) return;
    int32_t n_exp = a->layer_n_experts[layer_idx];
    int32_t top_k = pr->top_k > 0 ? pr->top_k : 10;
    int32_t t_actual = (n_routes >= top_k) ? (n_routes / top_k) : 1;
    if (t_actual > 16) t_actual = 16;

    int32_t n_obs = pr->n_pend_obs[layer_idx];
    if (n_obs > 0 && pr->pend_obs[layer_idx] != NULL) {
        uint8_t hit_tok[16][MAX_EXPERTS];
        for (int32_t tk = 0; tk < t_actual; ++tk) {
            memset(hit_tok[tk], 0, (size_t)n_exp);
            int32_t base = tk * top_k;
            int32_t lim = (base + top_k <= n_routes) ? (base + top_k) : n_routes;
            for (int32_t j = base; j < lim; ++j) {
                int32_t e = ids[j];
                if (e >= 0 && e < n_exp) hit_tok[tk][e] = 1;
            }
        }
        double gw[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        double gbl = 0.0;
        int32_t valid_n = 0;
        const PredObs *obs = pr->pend_obs[layer_idx];
        double bl = pr->b_layer[layer_idx];
        for (int32_t i = 0; i < n_obs; ++i) {
            int32_t tk = obs[i].tok_idx;
            int32_t e = obs[i].expert_id;
            if (tk < 0 || tk >= t_actual || e < 0 || e >= n_exp) continue;
            double z = bl;
            for (int f = 0; f < 8; ++f) z += (double)obs[i].feat[f] * pr->w[f];
            double p = pred_sigmoid(z);
            double err = p - (double)hit_tok[tk][e];
            for (int f = 0; f < 8; ++f) gw[f] += (double)obs[i].feat[f] * err;
            gbl += err;
            valid_n++;
        }
        if (valid_n > 0) {
            double inv_n = 1.0 / (double)valid_n;
            for (int f = 0; f < 8; ++f) {
                double g = gw[f] * inv_n + 0.01 * (pr->w[f] - pr->w_init[f]);
                pr->g2[f] += g * g;
                pr->w[f] -= 0.35 * g / sqrt(pr->g2[f]);
            }
            double gb = gbl * inv_n + 0.02 * pr->b_layer[layer_idx];
            pr->g2_layer[layer_idx] += gb * gb;
            pr->b_layer[layer_idx] -= 0.25 * gb / sqrt(pr->g2_layer[layer_idx]);
        }
        pr->n_pend_obs[layer_idx] = 0;
    }

    float *rec_l = pr->rec_dec[layer_idx];
    float *frq_l = pr->online_freq[layer_idx];
    for (int32_t e = 0; e < n_exp; ++e) rec_l[e] *= 0.6f;
    for (int32_t u = 0; u < n_uniq; ++u) {
        int32_t e = uniq_e[u];
        rec_l[e] += 0.6f;
        frq_l[e] += 1.0f;
    }
    int32_t save_n = (n_routes <= MAX_ACTIVE_PER_STEP) ? n_routes : MAX_ACTIVE_PER_STEP;
    memcpy(pr->last_ids[layer_idx], ids, (size_t)save_n * sizeof(int32_t));
    pr->last_n_ids[layer_idx] = save_n;
}

/* Core layer resolution shared by `arena_resolve_layer` and `arena_resolve_layer_split`.
 * Classifies unique experts into immediately-ready (`ST_HOT` or already-`JOB_DONE` confirmed LA)
 * vs pending (`P0` fallbacks or still-running confirmed LA), marks non-bypass fallbacks
 * `ST_FALLBACK_INFLIGHT` until `arena_join_layer` completes (preventing premature GPU reads),
 * sorts `P0` fallbacks by file offset ascending, and submits `P0` pread jobs.
 * Returns `n_cur_crit_jobs` (>= 0), or -1 on error / arena exhaustion.
 */
static int resolve_layer_core(
    FastArenaRing *a,
    int layer_idx,
    const int32_t *ids,
    int32_t n_routes,
    int32_t *uniq_e,
    uint8_t *uniq_ready,
    int32_t *out_n_uniq
) {
    if (layer_idx < 0 || layer_idx >= MAX_LAYERS || n_routes <= 0 || n_routes > MAX_ACTIVE_PER_STEP) {
        return -1;
    }
    if (a->n_cur_crit_jobs > 0 || a->n_fb_promote > 0) {
        arena_join_layer(a);
    }
    retire_previous_layer(a, layer_idx);

    uint64_t hcap = hot_capacity(a);
    int32_t n_exp = a->layer_n_experts[layer_idx];
    int32_t n_uniq = 0;
    uint8_t seen[MAX_EXPERTS];
    memset(seen, 0, (size_t)n_exp);

    a->n_cur_crit_jobs = 0;
    a->n_fb_promote = 0;
    int32_t fallbacks[MAX_ACTIVE_PER_STEP];
    int32_t n_fb = 0;

    /* 1. Mark all unique active experts inflight FIRST (protects hot hits during eviction/reclaim) */
    for (int32_t i = 0; i < n_routes; ++i) {
        int e = ids[i];
        if (e < 0 || e >= n_exp) return -1;
        if (!seen[e]) {
            seen[e] = 1;
            uniq_e[n_uniq++] = e;
            int32_t k = layer_idx * MAX_EXPERTS + e;
            a->entries[k].inflight_mark = 1;
            a->cur_inflight_keys[a->n_cur_inflight++] = k;
        }
    }

    /* 2. Classify hits, confirmed LA hits (ready if JOB_DONE & err==0, else pending), and fallbacks */
    uint64_t layer_miss_bytes = 0;
    int32_t n_la_hits_layer = 0;
    for (int32_t u = 0; u < n_uniq; ++u) {
        int e = uniq_e[u];
        int32_t k = layer_idx * MAX_EXPERTS + e;
        ExpertEntry *ent = &a->entries[k];
        if (ent->state == ST_HOT) {
            a->hits++;
            tier_touch(a, k);
            uniq_ready[u] = 1;
        } else if (ent->state == ST_RING_LA) {
            a->misses++;
            a->la_hits++;
            n_la_hits_layer++;
            layer_miss_bytes += ent->nbytes;
            ent->state = ST_RING_PINNED;
            a->pinned_keys[a->n_pinned++] = k;
            int32_t jid = ent->job_idx;
            ent->job_idx = -1;
            if (jid < 0) {
                uniq_ready[u] = 1;
            } else {
                int st = atomic_load_explicit(&a->jobs[jid].state, memory_order_acquire);
                if (st == JOB_DONE && a->jobs[jid].err == 0) {
                    atomic_store_explicit(&a->jobs[jid].state, JOB_FREE, memory_order_release);
                    uniq_ready[u] = 1;
                } else {
                    if (st == JOB_QUEUED) {
                        promote_job_to_p0(a, jid);
                    }
                    a->cur_crit_jobs[a->n_cur_crit_jobs++] = jid;
                    uniq_ready[u] = 0;
                }
            }
        } else {
            uniq_ready[u] = 0;
            fallbacks[n_fb++] = e;
        }
    }

    /* 2b. Immediately cancel/reclaim unselected P1 LA jobs targeting this layer! */
    int32_t keep_la = 0;
    for (int32_t i = 0; i < a->n_active_la; ++i) {
        int32_t k = a->active_la_keys[i];
        ExpertEntry *ent = &a->entries[k];
        if (ent->state != ST_RING_LA) continue;
        if ((k / MAX_EXPERTS) != layer_idx) {
            a->active_la_keys[keep_la++] = k;
            continue;
        }
        int32_t jid = ent->job_idx;
        if (jid >= 0) {
            int expected = JOB_QUEUED;
            if (atomic_compare_exchange_strong_explicit(
                    &a->jobs[jid].state, &expected, JOB_CANCELLED,
                    memory_order_acq_rel, memory_order_acquire)) {
                atomic_fetch_sub_explicit(&a->pending_p1, 1, memory_order_acq_rel);
                a->la_cancelled++;
                ent->job_idx = -1;
                ent->state = ST_ABSENT;
                free_push(a, ent->rate_id, ent->word_off);
                continue;
            }
            int st = atomic_load_explicit(&a->jobs[jid].state, memory_order_acquire);
            if (st == JOB_DONE) {
                atomic_store_explicit(&a->jobs[jid].state, JOB_FREE, memory_order_release);
                ent->job_idx = -1;
                ent->state = ST_ABSENT;
                a->la_wasted++;
                free_push(a, ent->rate_id, ent->word_off);
            } else {
                a->active_la_keys[keep_la++] = k;
            }
        } else {
            ent->state = ST_ABSENT;
            a->la_wasted++;
            free_push(a, ent->rate_id, ent->word_off);
        }
    }
    a->n_active_la = keep_la;

    /* 2c. Run per-token calibrated C11 OCO-AdaGrad truth update */
    if (a->pred.enabled) {
        pred_observe_truth(a, layer_idx, ids, n_routes, uniq_e, n_uniq);
    }

    /* 3. Sort fallbacks by file offset ascending (+6.9% USB/APFS multi-miss BW) */
    const int64_t *foffs = a->layer_file_offs[layer_idx];
    for (int32_t i = 1; i < n_fb; ++i) {
        int32_t key_e = fallbacks[i];
        int64_t key_off = foffs[key_e];
        int32_t j = i - 1;
        while (j >= 0 && foffs[fallbacks[j]] > key_off) {
            fallbacks[j + 1] = fallbacks[j];
            j--;
        }
        fallbacks[j + 1] = key_e;
    }

    /* 4. Allocate slots and submit P0 CRITICAL-PATH pread/preadv jobs (coalescing adjacent file runs!) */
    int fd_ubc = a->layer_fds[layer_idx];
    int fd_dir = a->layer_dir_fds[layer_idx];
    uint64_t bypass_used = 0;
    uint64_t pending_hot_bytes = 0;
    int fb_fds[MAX_ACTIVE_PER_STEP];
    int64_t fb_offs[MAX_ACTIVE_PER_STEP];
    void *fb_dsts[MAX_ACTIVE_PER_STEP];
    size_t fb_szs[MAX_ACTIVE_PER_STEP];
    int32_t fb_keys[MAX_ACTIVE_PER_STEP];
    for (int32_t f = 0; f < n_fb; ++f) {
        int e = fallbacks[f];
        int32_t k = layer_idx * MAX_EXPERTS + e;
        ExpertEntry *ent = &a->entries[k];
        uint8_t r = a->layer_rates[layer_idx][e];
        uint32_t sz = a->layer_sizes[layer_idx][e];
        a->misses++;
        a->miss_since_age++;
        layer_miss_bytes += sz;
        if (a->miss_since_age >= 4000) age_tiers(a);
        if (ent->seen_cnt < 15) ent->seen_cnt++;
        ent->freq += 1.0f;

        int min_b = min_occupied_tier(a);
        bool bypass = (
            a->bypass_headroom > 0
            && a->used_bytes + pending_hot_bytes + sz > hcap
            && bypass_used + sz <= a->bypass_headroom
            && min_b >= 1
            && ent->seen_cnt <= min_b
        );
        if (!bypass && hcap < pending_hot_bytes + sz) {
            bypass = true;
        }
        if (!bypass) {
            if (ensure_hot_budget(a, pending_hot_bytes + sz, hcap) != 0) {
                bypass = true;
            }
        }
        uint64_t woff = 0;
        if (acquire_slot(a, r, &woff, k, true) != 0) {
            /* Last resort: drain deferred LA jobs to free slots */
            drain_all_la_jobs(a);
            if (acquire_slot(a, r, &woff, k, true) != 0) return -1;
        }
        ent->word_off = woff;
        ent->nbytes = sz;
        ent->rate_id = r;
        if (bypass) {
            ent->state = ST_TRANSIENT;
            a->transient_keys[a->n_transient++] = k;
            bypass_used += sz;
        } else {
            ent->state = ST_FALLBACK_INFLIGHT;
            a->fb_promote_keys[a->n_fb_promote++] = k;
            pending_hot_bytes += sz;
        }
        /* Optional Dual-FD UBC isolation (default off: XNU UBC cached fd gives faster DMA & L2 hits!) */
        int use_fd = (a->dual_fd_decode && bypass) ? fd_dir : fd_ubc;
        fb_fds[f] = use_fd;
        fb_offs[f] = foffs[e];
        fb_dsts[f] = a->slab_base ? (void *)(a->slab_base + woff * 4ULL) : NULL;
        fb_szs[f] = sz;
        fb_keys[f] = k;
        a->reads++;
        a->transferred += sz;
    }
    /* Coalesce consecutive file-adjacent misses into single preadv syscalls (up to 8 iovs) */
    for (int32_t f = 0; f < n_fb; ) {
        int32_t run = 1;
        size_t total_sz = fb_szs[f];
        if (!a->dry_run && fb_dsts[f] != NULL) {
            while (f + run < n_fb && run < 8
                   && fb_fds[f + run] == fb_fds[f]
                   && fb_dsts[f + run] != NULL
                   && fb_offs[f + run] == fb_offs[f] + (int64_t)total_sz) {
                total_sz += fb_szs[f + run];
                run++;
            }
        }
        int32_t jid = -1;
        if (run > 1) {
            struct iovec iov[8];
            for (int32_t ri = 0; ri < run; ++ri) {
                iov[ri].iov_base = fb_dsts[f + ri];
                iov[ri].iov_len = fb_szs[f + ri];
            }
            jid = submit_job_iov(a, fb_fds[f], fb_offs[f], iov, run, total_sz, fb_keys[f], layer_idx, 0);
            if (jid < 0) {
                drain_all_la_jobs(a);
                jid = submit_job_iov(a, fb_fds[f], fb_offs[f], iov, run, total_sz, fb_keys[f], layer_idx, 0);
            }
        } else {
            jid = submit_job(a, fb_fds[f], fb_offs[f], fb_dsts[f], fb_szs[f], fb_keys[f], layer_idx, 0);
            if (jid < 0) {
                drain_all_la_jobs(a);
                jid = submit_job(a, fb_fds[f], fb_offs[f], fb_dsts[f], fb_szs[f], fb_keys[f], layer_idx, 0);
            }
        }
        if (jid >= 0) a->cur_crit_jobs[a->n_cur_crit_jobs++] = jid;
        f += run;
    }
    a->last_fb_count = n_fb;
    a->last_l1_misses = n_fb + n_la_hits_layer;
    a->last_resolved_layer = layer_idx;

    /* 5. Update per-layer EWMA miss bytes and adaptive-cadence Lagrange KKT DynQuota */
    double decay = (a->layer_calls < 224ULL) ? 0.85 : 0.90;
    if (a->layer_miss_ewma[layer_idx] == 0.0 && layer_miss_bytes > 0) {
        a->layer_miss_ewma[layer_idx] = (double)layer_miss_bytes;
    } else {
        a->layer_miss_ewma[layer_idx] = decay * a->layer_miss_ewma[layer_idx] + (1.0 - decay) * (double)layer_miss_bytes;
    }
    if (a->n_cur_crit_jobs == 0) {
        a->layer_stall_ewma[layer_idx] *= decay;
    }
    a->layer_calls++;
    uint64_t kkt_iv = (a->layer_calls <= 448ULL) ? 112ULL : 224ULL;
    if ((a->layer_calls % kkt_iv) == 0ULL) {
        update_kkt_quotas(a);
    }

    *out_n_uniq = n_uniq;
    return a->n_cur_crit_jobs;
}

/* Single C11 call: retire previous layer, resolve layer `layer_idx` routes,
 * sort P0 fallbacks by file offset ascending, submit P0 critical misses FIRST,
 * and emit GPU `out_blocks[n_routes]` & `out_rates[n_routes]`.
 * Returns `n_crit_jobs` (>= 0), or -1 on arena exhaustion.
 */
int arena_resolve_layer(
    FastArenaRing *a,
    int layer_idx,
    const int32_t *ids,
    int32_t n_routes,
    uint32_t *out_blocks,
    uint8_t *out_rates
) {
    int32_t uniq_e[MAX_ACTIVE_PER_STEP];
    uint8_t uniq_ready[MAX_ACTIVE_PER_STEP];
    int32_t n_uniq = 0;
    int n_crit = resolve_layer_core(a, layer_idx, ids, n_routes, uniq_e, uniq_ready, &n_uniq);
    if (n_crit < 0) return -1;

    /* Emit contiguous GPU block_offsets and rate_ids AFTER all allocations/reclaims! */
    for (int32_t i = 0; i < n_routes; ++i) {
        int e = ids[i];
        int32_t k = layer_idx * MAX_EXPERTS + e;
        out_blocks[i] = (uint32_t)(a->entries[k].word_off >> 2);
        out_rates[i] = a->layer_rates[layer_idx][e];
    }
    return n_crit;
}

/* Split resident vs pending deduplicated layer resolution for overlapped MoE execution.
 * Emits packed deduplicated expert lists for Pass A (immediately-ready experts, safe to
 * execute on GPU BEFORE `arena_join_layer`) and Pass B (pending P0/in-flight LA experts,
 * executed AFTER `arena_join_layer`), plus `inv_perm[n_routes]` mapping each original
 * route `r_idx` into `[0 .. n_ready_routes + n_pend_routes - 1]` for bit-exact reassembly.
 * Returns `n_crit_jobs` (>= 0), or -1 on error / arena exhaustion.
 */
int arena_resolve_layer_split(
    FastArenaRing *a,
    int layer_idx,
    const int32_t *ids,
    int32_t n_routes,
    int32_t top_k,
    int32_t max_m,
    uint32_t *ready_blocks,
    uint8_t *ready_rates,
    uint32_t *ready_cnt,
    uint8_t *ready_slots,
    uint8_t *ready_tok,
    uint32_t *pend_blocks,
    uint8_t *pend_rates,
    uint32_t *pend_cnt,
    uint8_t *pend_slots,
    uint8_t *pend_tok,
    uint32_t *inv_perm,
    int32_t *out_counts4
) {
    if (top_k <= 0 || max_m <= 0 || max_m > 16 || n_routes <= 0 || n_routes > 255) {
        return -1;
    }
    int32_t uniq_e[MAX_ACTIVE_PER_STEP];
    uint8_t uniq_ready[MAX_ACTIVE_PER_STEP];
    int32_t n_uniq = 0;
    int n_crit = resolve_layer_core(a, layer_idx, ids, n_routes, uniq_e, uniq_ready, &n_uniq);
    if (n_crit < 0) return -1;

    int16_t exp_to_u[MAX_EXPERTS];
    int16_t u_head[MAX_ACTIVE_PER_STEP];
    int16_t u_tail[MAX_ACTIVE_PER_STEP];
    int16_t r_next[MAX_ACTIVE_PER_STEP];
    for (int32_t u = 0; u < n_uniq; ++u) {
        exp_to_u[uniq_e[u]] = (int16_t)u;
        u_head[u] = -1;
        u_tail[u] = -1;
    }
    for (int32_t r_idx = 0; r_idx < n_routes; ++r_idx) {
        int32_t u = exp_to_u[ids[r_idx]];
        r_next[r_idx] = -1;
        if (u_tail[u] != -1) r_next[u_tail[u]] = (int16_t)r_idx;
        else u_head[u] = (int16_t)r_idx;
        u_tail[u] = (int16_t)r_idx;
    }

    /* Emit READY group partitioned [r == 3 first, r != 3 second] for 1.77x dedicated rtr1p75 dispatch! */
    int32_t n_ready_u = 0;
    int32_t n_ready_r3_u = 0;
    int32_t n_ready_r3_routes = 0;
    int32_t n_ready_oth_routes = 0;
    for (int pass_r3 = 1; pass_r3 >= 0; --pass_r3) {
        int32_t local_cur = 0;
        int32_t base_off = pass_r3 ? 0 : n_ready_r3_routes;
        for (int32_t u = 0; u < n_uniq; ++u) {
            if (!uniq_ready[u]) continue;
            int32_t e = uniq_e[u];
            uint8_t rt = a->layer_rates[layer_idx][e];
            if ((rt == 3) != (pass_r3 != 0)) continue;
            int32_t k = layer_idx * MAX_EXPERTS + e;
            uint32_t blk = (uint32_t)(a->entries[k].word_off >> 2);
            int16_t r_idx = u_head[u];
            while (r_idx != -1) {
                int32_t ru = n_ready_u++;
                ready_blocks[ru] = blk;
                ready_rates[ru] = rt;
                uint32_t cnt = 0;
                while (r_idx != -1 && (int32_t)cnt < max_m) {
                    int32_t lrow = local_cur++;
                    ready_slots[ru * max_m + (int32_t)cnt] = (uint8_t)lrow;
                    ready_tok[base_off + lrow] = (uint8_t)(r_idx / top_k);
                    inv_perm[r_idx] = (uint32_t)(base_off + lrow);
                    cnt++;
                    r_idx = r_next[r_idx];
                }
                ready_cnt[ru] = cnt;
            }
        }
        if (pass_r3) {
            n_ready_r3_u = n_ready_u;
            n_ready_r3_routes = local_cur;
        } else {
            n_ready_oth_routes = local_cur;
        }
    }
    int32_t n_ready_routes = n_ready_r3_routes + n_ready_oth_routes;

    /* Emit PENDING group partitioned [r == 3 first, r != 3 second] */
    int32_t n_pend_u = 0;
    int32_t n_pend_r3_u = 0;
    int32_t n_pend_r3_routes = 0;
    int32_t n_pend_oth_routes = 0;
    for (int pass_r3 = 1; pass_r3 >= 0; --pass_r3) {
        int32_t local_cur = 0;
        int32_t tok_off = pass_r3 ? 0 : n_pend_r3_routes;
        int32_t perm_base = n_ready_routes + tok_off;
        for (int32_t u = 0; u < n_uniq; ++u) {
            if (uniq_ready[u]) continue;
            int32_t e = uniq_e[u];
            uint8_t rt = a->layer_rates[layer_idx][e];
            if ((rt == 3) != (pass_r3 != 0)) continue;
            int32_t k = layer_idx * MAX_EXPERTS + e;
            uint32_t blk = (uint32_t)(a->entries[k].word_off >> 2);
            int16_t r_idx = u_head[u];
            while (r_idx != -1) {
                int32_t pu = n_pend_u++;
                pend_blocks[pu] = blk;
                pend_rates[pu] = rt;
                uint32_t cnt = 0;
                while (r_idx != -1 && (int32_t)cnt < max_m) {
                    int32_t lrow = local_cur++;
                    pend_slots[pu * max_m + (int32_t)cnt] = (uint8_t)lrow;
                    pend_tok[tok_off + lrow] = (uint8_t)(r_idx / top_k);
                    inv_perm[r_idx] = (uint32_t)(perm_base + lrow);
                    cnt++;
                    r_idx = r_next[r_idx];
                }
                pend_cnt[pu] = cnt;
            }
        }
        if (pass_r3) {
            n_pend_r3_u = n_pend_u;
            n_pend_r3_routes = local_cur;
        } else {
            n_pend_oth_routes = local_cur;
        }
    }
    int32_t n_pend_routes = n_pend_r3_routes + n_pend_oth_routes;

    out_counts4[0] = n_ready_u;
    out_counts4[1] = n_ready_routes;
    out_counts4[2] = n_pend_u;
    out_counts4[3] = n_pend_routes;
    out_counts4[4] = n_ready_r3_u;
    out_counts4[5] = n_ready_r3_routes;
    out_counts4[6] = n_pend_r3_u;
    out_counts4[7] = n_pend_r3_routes;
    return n_crit;
}

/* Wait for all critical-path P0 + confirmed-LA jobs of the current layer,
 * and promote completed non-bypass fallbacks from `ST_FALLBACK_INFLIGHT` -> `ST_HOT`.
 * Returns 0 on success, or first non-zero errno on pread failure.
 */
int arena_join_layer(FastArenaRing *a) {
    int first_err = 0;
    struct timespec ts0, ts1;
    bool measure = (!a->dry_run && a->n_cur_crit_jobs > 0 && a->last_resolved_layer >= 0 && a->last_resolved_layer < a->num_layers);
    if (measure) clock_gettime(CLOCK_MONOTONIC, &ts0);
    for (int32_t i = 0; i < a->n_cur_crit_jobs; ++i) {
        int err = wait_job(a, a->cur_crit_jobs[i]);
        if (err != 0 && first_err == 0) first_err = err;
    }
    if (measure) {
        clock_gettime(CLOCK_MONOTONIC, &ts1);
        double stall_ms = (double)(ts1.tv_sec - ts0.tv_sec) * 1e3
                        + (double)(ts1.tv_nsec - ts0.tv_nsec) * 1e-6;
        int lyr = a->last_resolved_layer;
        double decay = (a->layer_calls < 168ULL) ? 0.75 : ((a->layer_calls < 504ULL) ? 0.85 : 0.90);
        if (a->layer_stall_ewma[lyr] == 0.0) {
            a->layer_stall_ewma[lyr] = stall_ms;
        } else {
            a->layer_stall_ewma[lyr] = decay * a->layer_stall_ewma[lyr] + (1.0 - decay) * stall_ms;
        }
    }
    a->n_cur_crit_jobs = 0;
    for (int32_t i = 0; i < a->n_fb_promote; ++i) {
        int32_t k = a->fb_promote_keys[i];
        ExpertEntry *ent = &a->entries[k];
        if (ent->state != ST_FALLBACK_INFLIGHT) continue;
        if (first_err == 0) {
            ent->state = ST_HOT;
            tier_push_tail(a, ent->seen_cnt, k);
            a->used_bytes += ent->nbytes;
            a->layer_used[k / MAX_EXPERTS] += ent->nbytes;
        } else {
            ent->state = ST_ABSENT;
            free_push(a, ent->rate_id, ent->word_off);
        }
    }
    a->n_fb_promote = 0;
    return first_err;
}

/* Submit pre-ranked speculative P1 lookahead candidates (used by Sprint 11 OCO/Bellman too!).
 * Never evicts ST_HOT entries (strictly non-polluting).
 */
int arena_submit_candidates(
    FastArenaRing *a,
    int next_layer_idx,
    const int32_t *cand_ids,
    int32_t n_cand,
    int32_t max_submit
) {
    if (next_layer_idx < 0 || next_layer_idx >= MAX_LAYERS || n_cand <= 0 || max_submit <= 0) {
        return 0;
    }
    int32_t n_exp = a->layer_n_experts[next_layer_idx];
    int fd_ubc = a->layer_fds[next_layer_idx];
    int fd_dir = a->layer_dir_fds[next_layer_idx];
    const int64_t *foffs = a->layer_file_offs[next_layer_idx];

    /* 1. Select up to `max_submit` absent candidates (preserving admission priority) */
    int32_t sel_e[64];
    int32_t n_sel = 0;
    int32_t cap = max_submit;
    if (cap > 64) cap = 64;
    int32_t q_room = (MAX_LA_QUEUE - 8) - a->n_active_la;
    if (q_room <= 0) return 0;
    if (cap > q_room) cap = q_room;

    for (int32_t i = 0; i < n_cand && n_sel < cap; ++i) {
        int e = cand_ids[i];
        if (e < 0 || e >= n_exp) continue;
        int32_t k = next_layer_idx * MAX_EXPERTS + e;
        if (a->entries[k].state != ST_ABSENT) continue;
        bool dup = false;
        for (int32_t s = 0; s < n_sel; ++s) {
            if (sel_e[s] == e) { dup = true; break; }
        }
        if (!dup) sel_e[n_sel++] = e;
    }
    if (n_sel <= 0) return 0;

    /* 2. Sort selected P1 lookahead reads by ascending file offset (sequential NVMe/APFS access) */
    for (int32_t i = 1; i < n_sel; ++i) {
        int32_t key_e = sel_e[i];
        int64_t key_off = foffs[key_e];
        int32_t j = i - 1;
        while (j >= 0 && foffs[sel_e[j]] > key_off) {
            sel_e[j + 1] = sel_e[j];
            j--;
        }
        sel_e[j + 1] = key_e;
    }

    /* 3. Issue non-blocking UBC read-ahead hints + submit P1 pread jobs */
    int submitted = 0;
    for (int32_t i = 0; i < n_sel; ++i) {
        int e = sel_e[i];
        int32_t k = next_layer_idx * MAX_EXPERTS + e;
        ExpertEntry *ent = &a->entries[k];
        if (ent->state != ST_ABSENT) continue;
        if (a->n_active_la >= MAX_LA_QUEUE - 8) break;
        uint8_t r = a->layer_rates[next_layer_idx][e];
        uint32_t sz = a->layer_sizes[next_layer_idx][e];
        uint64_t woff = 0;
        if (acquire_slot(a, r, &woff, k, false) != 0) continue; /* non-polluting! */
        ent->word_off = woff;
        ent->nbytes = sz;
        ent->rate_id = r;
        ent->state = ST_RING_LA;
        /* Optional Dual-FD UBC isolation for P1 (default off: UBC cached reads keep L2 warm) */
        bool warm_reuse = (ent->freq >= 1.0f)
            || (a->pred.enabled && a->pred.online_freq[next_layer_idx][e] >= 1.0f);
        int use_fd = (a->dual_fd_decode && !warm_reuse) ? fd_dir : fd_ubc;
#ifdef F_RDADVISE
        if (!a->dry_run && use_fd == fd_ubc && fd_ubc >= 0) {
            struct radvisory ra;
            ra.ra_offset = (off_t)foffs[e];
            ra.ra_count = (int)sz;
            (void)fcntl(fd_ubc, F_RDADVISE, &ra);
        }
#endif
        void *dst = a->slab_base ? (void *)(a->slab_base + woff * 4ULL) : NULL;
        int32_t jid = submit_job(a, use_fd, foffs[e], dst, sz, k, next_layer_idx, 1);
        if (jid < 0) {
            ent->state = ST_ABSENT;
            free_push(a, r, woff);
            break;
        }
        ent->job_idx = jid;
        a->active_la_keys[a->n_active_la++] = k;
        a->la_submitted++;
        a->reads++;
        a->transferred += sz;
        submitted++;
    }
    return submitted;
}

/* Queue-Budgeted C11 in-place top-K lookahead submission directly on float32 scores (P1 priority).
 * `max_cold_t1`: cap on cold speculative reads/layer at T=1 (Track 1 Theorem 2: <=2 cold, margin>=+0.005).
 * `max_cold_tm`: cap on cold speculative reads/layer at T>=2 when `last_fb_count == 0` (0 when fb > 0!).
 */
int arena_submit_lookahead(
    FastArenaRing *a,
    int next_layer_idx,
    const float *scores,
    int32_t t_len,
    float min_margin_t1,
    int32_t max_k_t1,
    int32_t max_cold_t1,
    float min_margin_tm,
    int32_t max_cold_tm
) {
    if (next_layer_idx < 0 || next_layer_idx >= MAX_LAYERS || t_len <= 0) return 0;

    int32_t n_exp = a->layer_n_experts[next_layer_idx];
    if (n_exp <= 0) return 0;
    int32_t max_cold = (t_len == 1) ? max_cold_t1 : ((a->last_fb_count > 0) ? 0 : max_cold_tm);
    if (max_cold <= 0) return 0;

    int cap = (t_len == 1) ? max_k_t1 : 10;
    if (cap < 1) cap = 1;
    if (cap > 16) cap = 16;
    if (cap > n_exp) cap = n_exp;
    int k10 = (cap < 10) ? (cap - 1) : 9;
    float min_margin = (t_len == 1) ? min_margin_t1 : min_margin_tm;

    /* Collect cold candidates above margin, ranked by descending margin */
    int32_t cand_e[64];
    float cand_m[64];
    int32_t n_cand = 0;

    for (int32_t tk = 0; tk < t_len; ++tk) {
        const float *sp = scores + (size_t)tk * (size_t)n_exp;
        int top_idx[16];
        float top_val[16];
        int cnt = 0;
        float min_v = -1e30f;
        for (int e = 0; e < n_exp; ++e) {
            float v = sp[e];
            if (cnt < cap || v > min_v) {
                int pos = (cnt < cap) ? cnt++ : (cap - 1);
                while (pos > 0 && v > top_val[pos - 1]) {
                    top_val[pos] = top_val[pos - 1];
                    top_idx[pos] = top_idx[pos - 1];
                    pos--;
                }
                top_val[pos] = v;
                top_idx[pos] = e;
                min_v = top_val[cnt - 1];
            }
        }
        float thresh = top_val[k10] + min_margin;
        for (int i = 0; i < cnt; ++i) {
            if (top_val[i] < thresh) break;
            int e = top_idx[i];
            int32_t k = next_layer_idx * MAX_EXPERTS + e;
            if (a->entries[k].state != ST_ABSENT) continue;
            float margin = top_val[i] - top_val[k10];
            /* Deduplicate across tokens in T>=2 keeping highest margin */
            int existing = -1;
            for (int c = 0; c < n_cand; ++c) {
                if (cand_e[c] == e) { existing = c; break; }
            }
            if (existing >= 0) {
                if (margin > cand_m[existing]) cand_m[existing] = margin;
            } else if (n_cand < 64) {
                cand_e[n_cand] = e;
                cand_m[n_cand] = margin;
                n_cand++;
            }
        }
    }
    if (n_cand <= 0) return 0;

    /* Insertion sort candidates by descending margin (matches descending p_e!) */
    for (int32_t i = 1; i < n_cand; ++i) {
        int32_t ke = cand_e[i];
        float km = cand_m[i];
        int32_t j = i - 1;
        while (j >= 0 && cand_m[j] < km) {
            cand_e[j + 1] = cand_e[j];
            cand_m[j + 1] = cand_m[j];
            j--;
        }
        cand_e[j + 1] = ke;
        cand_m[j + 1] = km;
    }

    return arena_submit_candidates(a, next_layer_idx, cand_e, n_cand, max_cold);
}

/* Flush all active ring/transient/LA state cleanly before exporting back to Python `_Arena`. */
void arena_flush_all(FastArenaRing *a) {
    arena_join_layer(a);
    retire_previous_layer(a, -1);
    drain_all_la_jobs(a);
    /* Wait until any cancelled jobs have been popped by workers if needed (safe at close) */
}

/* Export resident ST_HOT entries in tier order (tier 0..15, oldest->newest) for round-trip to `_Arena`. */
int32_t arena_export_hot(
    const FastArenaRing *a,
    int32_t *out_layers,
    int32_t *out_experts,
    uint64_t *out_woffs,
    uint8_t *out_tiers,
    uint8_t *out_seen,
    float *out_freqs,
    int32_t max_out
) {
    int32_t n = 0;
    for (int t = 0; t < NUM_TIERS; ++t) {
        int32_t k = a->tiers[t].head;
        while (k != -1 && n < max_out) {
            const ExpertEntry *ent = &a->entries[k];
            out_layers[n] = k / MAX_EXPERTS;
            out_experts[n] = k % MAX_EXPERTS;
            out_woffs[n] = ent->word_off;
            out_tiers[n] = (uint8_t)t;
            out_seen[n] = ent->seen_cnt;
            out_freqs[n] = ent->freq;
            n++;
            k = ent->next;
        }
    }
    return n;
}

int32_t arena_export_free_pages(const FastArenaRing *a, int32_t *out_pages, int32_t max_out) {
    int32_t n = (a->n_free_pages < max_out) ? a->n_free_pages : max_out;
    for (int32_t i = 0; i < n; ++i) out_pages[i] = a->free_pages[i];
    return n;
}

int32_t arena_export_free_slots(const FastArenaRing *a, int rate_id, uint64_t *out_woffs, int32_t max_out) {
    if (rate_id < 0 || rate_id >= MAX_RATES) return 0;
    const FreeStack *fs = &a->free_pools[rate_id];
    int32_t n = (fs->top < max_out) ? fs->top : max_out;
    for (int32_t i = 0; i < n; ++i) out_woffs[i] = fs->items[i];
    return n;
}

/* Fast O(n) cold-state query for Python OCO-AdaGrad lookahead predictor.
 * Writes out_absent[i] = 1 iff (layer_idx, ids[i]) is currently ST_ABSENT (eligible for LA).
 */
void arena_check_absent(
    const FastArenaRing *a,
    int layer_idx,
    const int32_t *ids,
    int32_t n,
    uint8_t *out_absent
) {
    if (layer_idx < 0 || layer_idx >= MAX_LAYERS) {
        if (n > 0) memset(out_absent, 0, (size_t)n);
        return;
    }
    int32_t n_exp = a->layer_n_experts[layer_idx];
    int32_t base = layer_idx * MAX_EXPERTS;
    for (int32_t i = 0; i < n; ++i) {
        int32_t e = ids[i];
        out_absent[i] = (e >= 0 && e < n_exp && a->entries[base + e].state == ST_ABSENT) ? 1 : 0;
    }
}

void arena_get_stats(const FastArenaRing *a, uint64_t *out12) {
    out12[0] = a->hits;
    out12[1] = a->misses;
    out12[2] = a->reads;
    out12[3] = a->transferred;
    out12[4] = a->moves;
    out12[5] = a->used_bytes;
    out12[6] = a->la_submitted;
    out12[7] = a->la_hits;
    out12[8] = a->la_wasted;
    out12[9] = a->la_cancelled;
    out12[10] = a->zero_copy_admits;
    out12[11] = (uint64_t)a->last_fb_count;
}

int32_t arena_active_la_count(const FastArenaRing *a) {
    int32_t p0 = atomic_load_explicit(&((FastArenaRing *)a)->pending_p0, memory_order_acquire);
    int32_t p1 = atomic_load_explicit(&((FastArenaRing *)a)->pending_p1, memory_order_acquire);
    int32_t tot = p0 + p1;
    return tot > 0 ? tot : 0;
}

double arena_service_ms_ewma(const FastArenaRing *a) {
    return a->service_ms_ewma;
}

/* =========================================================================
 * C11 Calibrated OCO-AdaGrad + Bellman-Overhang Lookahead Predictor
 * ========================================================================= */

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
) {
    if (!a || a->num_layers <= 0) return -1;
    LookaheadPred *pr = &a->pred;
    if (rank < 0) rank = 0;
    if (rank > PRED_MAX_RANK) rank = PRED_MAX_RANK;
    if (scan_k < 1) scan_k = 1;
    if (scan_k > PRED_MAX_SCAN_K) scan_k = PRED_MAX_SCAN_K;

    free(pr->biases);
    free(pr->wn_ratio);
    free(pr->bilin_u);
    free(pr->bilin_vt);
    for (int l = 0; l < MAX_LAYERS; ++l) {
        free(pr->pend_obs[l]);
        pr->pend_obs[l] = NULL;
        pr->n_pend_obs[l] = 0;
    }

    pr->rank = rank;
    pr->top_k = top_k > 0 ? top_k : 10;
    pr->scan_k = scan_k;
    size_t le_sz = (size_t)MAX_LAYERS * (size_t)MAX_EXPERTS;
    pr->biases = (float *)calloc(le_sz, sizeof(float));
    pr->wn_ratio = (float *)calloc(le_sz, sizeof(float));
    if (!pr->biases || !pr->wn_ratio) return -1;
    if (rank > 0) {
        size_t b_sz = le_sz * (size_t)rank;
        pr->bilin_u = (uint16_t *)calloc(b_sz, sizeof(uint16_t));
        pr->bilin_vt = (uint16_t *)calloc(b_sz, sizeof(uint16_t));
        if (!pr->bilin_u || !pr->bilin_vt) return -1;
    } else {
        pr->bilin_u = NULL;
        pr->bilin_vt = NULL;
    }

    memset(pr->has_bilin, 0, sizeof(pr->has_bilin));
    for (int l = 0; l < a->num_layers; ++l) {
        int32_t ne = a->layer_n_experts[l];
        memcpy(pr->biases + (size_t)l * MAX_EXPERTS, biases + (size_t)l * ne, (size_t)ne * sizeof(float));
        memcpy(pr->wn_ratio + (size_t)l * MAX_EXPERTS, wn_ratio + (size_t)l * ne, (size_t)ne * sizeof(float));
        memcpy(pr->rec_dec[l], rec_dec + (size_t)l * ne, (size_t)ne * sizeof(float));
        memcpy(pr->online_freq[l], online_freq + (size_t)l * ne, (size_t)ne * sizeof(float));
        pr->b_layer[l] = b_layer[l];
        pr->g2_layer[l] = g2_layer[l];
        pr->last_n_ids[l] = 0;
        pr->pend_obs[l] = (PredObs *)malloc(PRED_MAX_OBS * sizeof(PredObs));
        if (!pr->pend_obs[l]) return -1;
    }
    memcpy(pr->w_init, w_init, 8 * sizeof(double));
    memcpy(pr->w, w, 8 * sizeof(double));
    memcpy(pr->g2, g2, 8 * sizeof(double));
    for (int r = 0; r < scan_k; ++r) {
        pr->log1p_ranks[r] = log1pf((float)r) - 2.0f;
    }

    pr->theta_t1 = 0.35;
    pr->theta_tm = 0.42;
    pr->kappa_t1 = 0.25;
    pr->kappa_tm = 0.40;
    pr->c_slack_t1_gdp = 2.0;
    pr->c_slack_t1_dsa = 3.5;
    pr->c_slack_tm_gdp = 2.8;
    pr->c_slack_tm_dsa = 5.2;
    pr->max_sub_t1 = 6;
    pr->max_sub_tm = 8;
    pr->prep_layer = -1;
    pr->prep_n = 0;
    pr->enabled = 1;
    return 0;
}

void arena_pred_set_bilin(
    FastArenaRing *a,
    int layer_idx,
    const uint16_t *u_f16,
    const uint16_t *v_f16,
    float bilin_scale
) {
    if (!a || !a->pred.enabled || a->pred.rank <= 0) return;
    if (layer_idx < 0 || layer_idx >= a->num_layers) return;
    int32_t ne = a->layer_n_experts[layer_idx];
    int32_t rk = a->pred.rank;
    uint16_t *dst_u = a->pred.bilin_u + (size_t)layer_idx * MAX_EXPERTS * (size_t)rk;
    uint16_t *dst_vt = a->pred.bilin_vt + (size_t)layer_idx * MAX_EXPERTS * (size_t)rk;
    memcpy(dst_u, u_f16, (size_t)ne * (size_t)rk * sizeof(uint16_t));
    /* Transpose v[rk, ne] -> vt[ne, rk] for contiguous per-expert vector loads */
    for (int32_t e = 0; e < ne; ++e) {
        uint16_t *row = dst_vt + (size_t)e * (size_t)rk;
        for (int32_t r = 0; r < rk; ++r) {
            row[r] = v_f16[(size_t)r * (size_t)ne + (size_t)e];
        }
    }
    a->pred.bilin_scale[layer_idx] = bilin_scale > 1e-6f ? bilin_scale : 1e-4f;
    a->pred.has_bilin[layer_idx] = 1;
}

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
) {
    if (!a) return;
    LookaheadPred *pr = &a->pred;
    pr->theta_t1 = theta_t1;
    pr->theta_tm = theta_tm;
    pr->kappa_t1 = kappa_t1;
    pr->kappa_tm = kappa_tm;
    pr->c_slack_t1_gdp = c_slack_t1_gdp;
    pr->c_slack_t1_dsa = c_slack_t1_dsa;
    pr->c_slack_tm_gdp = c_slack_tm_gdp;
    pr->c_slack_tm_dsa = c_slack_tm_dsa;
    pr->max_sub_t1 = max_sub_t1;
    pr->max_sub_tm = max_sub_tm;
}

void arena_pred_export_state(
    const FastArenaRing *a,
    double *w,
    double *g2,
    double *b_layer,
    double *g2_layer,
    float *rec_dec,
    float *online_freq
) {
    if (!a || !a->pred.enabled) return;
    const LookaheadPred *pr = &a->pred;
    memcpy(w, pr->w, 8 * sizeof(double));
    memcpy(g2, pr->g2, 8 * sizeof(double));
    for (int l = 0; l < a->num_layers; ++l) {
        int32_t ne = a->layer_n_experts[l];
        b_layer[l] = pr->b_layer[l];
        g2_layer[l] = pr->g2_layer[l];
        memcpy(rec_dec + (size_t)l * ne, pr->rec_dec[l], (size_t)ne * sizeof(float));
        memcpy(online_freq + (size_t)l * ne, pr->online_freq[l], (size_t)ne * sizeof(float));
    }
}

/* Phase 1 (can run DURING P0 I/O overlap!): rank cold top-scan_k candidates in C11 (<8 us). */
int arena_prepare_lookahead(
    FastArenaRing *a,
    int next_layer_idx,
    const float *scores,
    int32_t t_len,
    int is_dsa_target
) {
    if (!a || !a->pred.enabled || next_layer_idx < 0 || next_layer_idx >= a->num_layers || t_len <= 0) {
        return 0;
    }
    LookaheadPred *pr = &a->pred;
    int32_t n_exp = a->layer_n_experts[next_layer_idx];
    if (n_exp <= 0) return 0;
    int32_t scan_k = (pr->scan_k < n_exp) ? pr->scan_k : n_exp;
    int32_t k10 = (pr->top_k - 1 < scan_k - 1) ? (pr->top_k - 1) : (scan_k - 1);
    int32_t k11 = (pr->top_k < scan_k - 1) ? pr->top_k : (scan_k - 1);
    int32_t rk = pr->rank;

    /* Precompute bilinear previous-layer mean ONCE outside token loop! */
    float v_mean[PRED_MAX_RANK];
    bool use_bilin = false;
    const uint16_t *u_mat = NULL;
    if (rk > 0 && next_layer_idx > 0 && pr->has_bilin[next_layer_idx] && pr->last_n_ids[next_layer_idx - 1] > 0) {
        int32_t prev_n = pr->last_n_ids[next_layer_idx - 1];
        const int32_t *prev_ids = pr->last_ids[next_layer_idx - 1];
        const uint16_t *vt_mat = pr->bilin_vt + (size_t)next_layer_idx * MAX_EXPERTS * (size_t)rk;
        for (int32_t r = 0; r < rk; ++r) v_mean[r] = 0.0f;
        for (int32_t i = 0; i < prev_n; ++i) {
            const uint16_t *row = vt_mat + (size_t)prev_ids[i] * (size_t)rk;
            for (int32_t r = 0; r < rk; ++r) v_mean[r] += lamq_f16_to_f32(row[r]);
        }
        float inv_pn = 1.0f / (float)prev_n;
        for (int32_t r = 0; r < rk; ++r) v_mean[r] *= inv_pn;
        u_mat = pr->bilin_u + (size_t)next_layer_idx * MAX_EXPERTS * (size_t)rk;
        use_bilin = true;
    }

    const float *b_l = pr->biases + (size_t)next_layer_idx * MAX_EXPERTS;
    const float *wn_l = pr->wn_ratio + (size_t)next_layer_idx * MAX_EXPERTS;
    const float *rec_l = pr->rec_dec[next_layer_idx];
    const float *frq_l = pr->online_freq[next_layer_idx];
    double bl = pr->b_layer[next_layer_idx];
    int32_t base_k = next_layer_idx * MAX_EXPERTS;

    double union_not[MAX_EXPERTS];
    uint8_t cand_seen[MAX_EXPERTS];
    int32_t cand_list[64];
    int32_t n_union = 0;
    memset(cand_seen, 0, (size_t)n_exp);

    PredObs *obs_buf = pr->pend_obs[next_layer_idx];
    int32_t n_obs = 0;

    for (int32_t tk = 0; tk < t_len; ++tk) {
        const float *sp = scores + (size_t)tk * (size_t)n_exp;
        int32_t top_idx[PRED_MAX_SCAN_K];
        float top_val[PRED_MAX_SCAN_K];
        int32_t cnt = 0;
        float min_v = -1e30f;
        for (int32_t e = 0; e < n_exp; ++e) {
            float v = sp[e];
            if (cnt < scan_k || v > min_v) {
                int32_t pos = (cnt < scan_k) ? cnt++ : (scan_k - 1);
                while (pos > 0 && v > top_val[pos - 1]) {
                    top_val[pos] = top_val[pos - 1];
                    top_idx[pos] = top_idx[pos - 1];
                    pos--;
                }
                top_val[pos] = v;
                top_idx[pos] = e;
                min_v = top_val[cnt - 1];
            }
        }

        int32_t cold_e[PRED_MAX_SCAN_K];
        int32_t cold_r[PRED_MAX_SCAN_K];
        int32_t n_c = 0;
        for (int32_t r = 0; r < cnt; ++r) {
            int32_t e = top_idx[r];
            if (a->entries[base_k + e].state == ST_ABSENT) {
                cold_e[n_c] = e;
                cold_r[n_c] = r;
                n_c++;
            }
        }
        if (n_c == 0) continue;

        float mid = 0.5f * (top_val[k10] + top_val[k11]);
        float mean_t = 0.0f;
        for (int32_t r = 0; r < cnt; ++r) mean_t += top_val[r];
        mean_t /= (float)cnt;
        float var_t = 0.0f;
        for (int32_t r = 0; r < cnt; ++r) {
            float dv = top_val[r] - mean_t;
            var_t += dv * dv;
        }
        float sd_top = sqrtf(var_t / (float)cnt) + 1e-4f;

        /* Bilinear standardization across cold candidates */
        float b_z[PRED_MAX_SCAN_K];
        if (use_bilin) {
            float b_raw[PRED_MAX_SCAN_K];
            float b_mean = 0.0f;
            for (int32_t ci = 0; ci < n_c; ++ci) {
                const uint16_t *ur = u_mat + (size_t)cold_e[ci] * (size_t)rk;
                float acc = 0.0f;
                for (int32_t r = 0; r < rk; ++r) acc += lamq_f16_to_f32(ur[r]) * v_mean[r];
                b_raw[ci] = acc;
                b_mean += acc;
            }
            b_mean /= (float)n_c;
            float b_sd = pr->bilin_scale[next_layer_idx];
            if (n_c > 2) {
                float bv = 0.0f;
                for (int32_t ci = 0; ci < n_c; ++ci) {
                    float d = b_raw[ci] - b_mean;
                    bv += d * d;
                }
                b_sd += sqrtf(bv / (float)n_c);
            }
            for (int32_t ci = 0; ci < n_c; ++ci) {
                float z = (b_raw[ci] - b_mean) / b_sd;
                if (z < -4.0f) z = -4.0f;
                if (z > 4.0f) z = 4.0f;
                b_z[ci] = z;
            }
        } else {
            for (int32_t ci = 0; ci < n_c; ++ci) b_z[ci] = 0.0f;
        }

        for (int32_t ci = 0; ci < n_c; ++ci) {
            int32_t e = cold_e[ci];
            float sc_c = sp[e];
            float d_mid = sc_c - mid;
            float b_c = b_l[e];
            float p_raw = sc_c - b_c;
            if (p_raw < 1e-5f) p_raw = 1e-5f;
            if (p_raw > 1.0f - 1e-5f) p_raw = 1.0f - 1e-5f;
            float p_need = mid - b_c;
            if (p_need < 1e-5f) p_need = 1e-5f;
            if (p_need > 1.0f - 1e-5f) p_need = 1.0f - 1e-5f;
            float probit_z = (logf(p_raw / (1.0f - p_raw)) - logf(p_need / (1.0f - p_need)))
                           / (wn_l[e] + 1e-4f);
            if (probit_z < -10.0f) probit_z = -10.0f;
            if (probit_z > 10.0f) probit_z = 10.0f;

            float f1 = d_mid * 5.0f;
            if (f1 < -5.0f) f1 = -5.0f;
            if (f1 > 5.0f) f1 = 5.0f;
            float f2 = d_mid / sd_top;
            if (f2 < -5.0f) f2 = -5.0f;
            if (f2 > 5.0f) f2 = 5.0f;

            float feat[8];
            feat[0] = 1.0f;
            feat[1] = f1;
            feat[2] = f2;
            feat[3] = probit_z * 0.25f;
            feat[4] = pr->log1p_ranks[cold_r[ci]];
            feat[5] = b_z[ci];
            feat[6] = rec_l[e];
            feat[7] = log1pf(frq_l[e]) * 0.5f;

            double z = bl;
            for (int f = 0; f < 8; ++f) z += (double)feat[f] * pr->w[f];
            double prob = pred_sigmoid(z);

            if (obs_buf != NULL && n_obs < PRED_MAX_OBS) {
                obs_buf[n_obs].expert_id = e;
                obs_buf[n_obs].tok_idx = tk;
                memcpy(obs_buf[n_obs].feat, feat, 8 * sizeof(float));
                n_obs++;
            }

            if (!cand_seen[e]) {
                if (n_union < 64) {
                    cand_seen[e] = 1;
                    union_not[e] = 1.0 - prob;
                    cand_list[n_union++] = e;
                }
            } else {
                union_not[e] *= (1.0 - prob);
            }
        }
    }

    pr->n_pend_obs[next_layer_idx] = n_obs;
    pr->prep_layer = next_layer_idx;
    pr->prep_t_len = t_len;
    pr->prep_is_dsa = is_dsa_target;
    pr->prep_n = n_union;

    for (int32_t i = 0; i < n_union; ++i) {
        int32_t e = cand_list[i];
        pr->prep_ids[i] = e;
        pr->prep_probs[i] = (float)(1.0 - union_not[e]);
    }
    /* Insertion sort by descending union probability */
    for (int32_t i = 1; i < n_union; ++i) {
        int32_t ke = pr->prep_ids[i];
        float kp = pr->prep_probs[i];
        int32_t j = i - 1;
        while (j >= 0 && pr->prep_probs[j] < kp) {
            pr->prep_ids[j + 1] = pr->prep_ids[j];
            pr->prep_probs[j + 1] = pr->prep_probs[j];
            j--;
        }
        pr->prep_ids[j + 1] = ke;
        pr->prep_probs[j + 1] = kp;
    }
    return n_union;
}

/* Phase 2 (runs right AFTER join_layer in <2 us): Bellman-Overhang admission using live queue depth & service EWMA! */
int arena_commit_lookahead(FastArenaRing *a, int next_layer_idx) {
    if (!a || !a->pred.enabled) return 0;
    LookaheadPred *pr = &a->pred;
    if (pr->prep_layer != next_layer_idx || pr->prep_n <= 0) {
        pr->prep_layer = -1;
        pr->prep_n = 0;
        return 0;
    }

    double t_e = a->service_ms_ewma;
    if (t_e < 0.08) t_e = 0.08;
    if (t_e > 1.35) t_e = 1.35;

    double c_slack, theta_floor, kappa;
    int32_t max_sub;
    if (pr->prep_t_len == 1) {
        c_slack = pr->prep_is_dsa ? pr->c_slack_t1_dsa : pr->c_slack_t1_gdp;
        theta_floor = pr->theta_t1;
        kappa = pr->kappa_t1;
        max_sub = pr->max_sub_t1 + (pr->prep_is_dsa ? 2 : 0);
    } else {
        c_slack = pr->prep_is_dsa ? pr->c_slack_tm_dsa : pr->c_slack_tm_gdp;
        theta_floor = pr->theta_tm;
        kappa = pr->kappa_tm;
        max_sub = pr->max_sub_tm + (pr->prep_is_dsa ? 2 : 0);
    }

    int32_t pend_now = arena_active_la_count(a);
    double q_ms = (double)pend_now * t_e;
    int32_t admit_ids[64];
    int32_t n_admit = 0;
    for (int32_t i = 0; i < pr->prep_n; ++i) {
        double p_e = (double)pr->prep_probs[i];
        double overhang = (q_ms + t_e > c_slack) ? (q_ms + t_e - c_slack) : 0.0;
        double theta_star;
        if (a->smooth_overhang) {
            theta_star = theta_floor + kappa * (overhang / t_e);
            if (theta_star > 0.88) theta_star = 0.88;
        } else {
            theta_star = (overhang + kappa * t_e) / t_e;
            if (theta_star < theta_floor) theta_star = theta_floor;
            if (theta_star > 0.92) theta_star = 0.92;
        }
        if (p_e < theta_star) break;
        admit_ids[n_admit++] = pr->prep_ids[i];
        q_ms += t_e;
        if (n_admit >= max_sub) break;
    }

    pr->prep_layer = -1;
    pr->prep_n = 0;
    if (n_admit <= 0) return 0;
    return arena_submit_candidates(a, next_layer_idx, admit_ids, n_admit, n_admit);
}

int arena_submit_oco_lookahead(
    FastArenaRing *a,
    int next_layer_idx,
    const float *scores,
    int32_t t_len,
    int is_dsa_target
) {
    if (arena_prepare_lookahead(a, next_layer_idx, scores, t_len, is_dsa_target) <= 0) return 0;
    return arena_commit_lookahead(a, next_layer_idx);
}

/* Strict internal invariant checker for unit tests (returns 0 on 100% pass). */
int arena_verify_invariants(const FastArenaRing *a) {
    uint64_t hot_bytes = 0;
    uint64_t lyr_bytes[MAX_LAYERS];
    memset(lyr_bytes, 0, sizeof(lyr_bytes));
    int32_t hot_count_entries = 0;

    for (int32_t k = 0; k < MAX_KEYS; ++k) {
        const ExpertEntry *ent = &a->entries[k];
        if (ent->state == ST_HOT) {
            hot_bytes += ent->nbytes;
            lyr_bytes[k / MAX_EXPERTS] += ent->nbytes;
            hot_count_entries++;
        }
        if (ent->state != ST_ABSENT) {
            int32_t pg = 0;
            int32_t s = slot_idx_of(a, ent->word_off, ent->rate_id, &pg);
            if (pg < 0 || pg >= a->n_pages || a->page_rate[pg] != (int8_t)ent->rate_id) return 1;
            if (a->slot_owner[(size_t)pg * (size_t)a->max_slots_per_page + (size_t)s] != k) return 2;
        }
    }
    if (hot_bytes != a->used_bytes) return 3;
    for (int l = 0; l < a->num_layers; ++l) {
        if (lyr_bytes[l] != a->layer_used[l]) return 4;
    }

    int32_t hot_count_tiers = 0;
    for (int t = 0; t < NUM_TIERS; ++t) {
        int32_t cnt = 0;
        int32_t prev = -1;
        int32_t k = a->tiers[t].head;
        while (k != -1) {
            const ExpertEntry *ent = &a->entries[k];
            if (ent->state != ST_HOT || ent->tier != (uint8_t)t || ent->prev != prev) return 5;
            prev = k;
            k = ent->next;
            cnt++;
        }
        if (prev != a->tiers[t].tail || cnt != a->tiers[t].count) return 6;
        hot_count_tiers += cnt;
    }
    if (hot_count_tiers != hot_count_entries) return 7;

    /* Verify exact slot conservation on every non-free page */
    int32_t free_count_by_rate[MAX_RATES];
    memset(free_count_by_rate, 0, sizeof(free_count_by_rate));
    int32_t free_pg_seen = 0;
    for (int32_t pg = 0; pg < a->n_pages; ++pg) {
        int8_t r = a->page_rate[pg];
        if (r < 0) {
            free_pg_seen++;
            continue;
        }
        int32_t spp = a->slots_per_page[r];
        const int32_t *owners = &a->slot_owner[(size_t)pg * (size_t)a->max_slots_per_page];
        for (int32_t s = 0; s < spp; ++s) {
            if (owners[s] < 0) free_count_by_rate[r]++;
        }
    }
    if (free_pg_seen != a->n_free_pages) return 8;
    for (int r = 0; r < MAX_RATES; ++r) {
        if (free_count_by_rate[r] != a->free_pools[r].top) return 9;
    }
    return 0;
}

int32_t arena_last_l1_misses(const FastArenaRing *a) {
    return a ? a->last_l1_misses : 0;
}

/* =========================================================================
 * Batched Prefill Streaming Helpers (Zero Hot-Arena Eviction)
 * ========================================================================= */

void arena_prefill_prepare(FastArenaRing *a) {
    if (!a) return;
    if (a->n_cur_crit_jobs > 0 || a->n_fb_promote > 0) {
        arena_join_layer(a);
    }
    drain_all_la_jobs(a);
    retire_previous_layer(a, -1);
}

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
) {
    if (!a || layer_idx < 0 || layer_idx >= MAX_LAYERS || n_active < 0 || n_active > MAX_EXPERTS) {
        return -1;
    }
    if (!out_n_hits || !out_n_misses) return -1;
    int32_t n_exp = a->layer_n_experts[layer_idx];
    if (n_exp <= 0) return -1;

    int32_t n_hits = 0;
    int32_t n_misses = 0;
    for (int32_t u = 0; u < n_active; ++u) {
        uint32_t e = active_experts[u];
        if (e >= (uint32_t)n_exp) return -1;
        uint32_t cnt = active_counts ? active_counts[u] : 1u;
        int32_t k = layer_idx * MAX_EXPERTS + (int32_t)e;
        ExpertEntry *ent = &a->entries[k];
        ent->freq += (float)cnt;
        if (a->pred.enabled) {
            a->pred.online_freq[layer_idx][e] += (float)cnt;
        }
        if (ent->state == ST_HOT) {
            a->hits += (uint64_t)cnt;
            if (ent->seen_cnt < 15) ent->seen_cnt++;
            if (hit_indices) hit_indices[n_hits] = (uint32_t)u;
            if (hit_blocks)  hit_blocks[n_hits]  = (uint32_t)(ent->word_off >> 2);
            if (hit_rates)   hit_rates[n_hits]   = a->layer_rates[layer_idx][e];
            n_hits++;
        } else {
            a->misses++;
            if (cnt > 1u) a->hits += (uint64_t)(cnt - 1u);
            if (ent->seen_cnt < 15) ent->seen_cnt++;
            if (miss_indices)   miss_indices[n_misses]   = (uint32_t)u;
            if (miss_file_offs) miss_file_offs[n_misses] = a->layer_file_offs[layer_idx][e];
            if (miss_sizes)     miss_sizes[n_misses]     = a->layer_sizes[layer_idx][e];
            if (miss_rates)     miss_rates[n_misses]     = a->layer_rates[layer_idx][e];
            n_misses++;
        }
    }

    /* Sort misses by ascending file offset for sequential coalesced NVMe reads */
    if (n_misses > 1 && miss_file_offs && miss_indices && miss_sizes && miss_rates) {
        for (int32_t i = 1; i < n_misses; ++i) {
            uint32_t k_idx = miss_indices[i];
            int64_t  k_off = miss_file_offs[i];
            uint32_t k_sz  = miss_sizes[i];
            uint8_t  k_rt  = miss_rates[i];
            int32_t j = i - 1;
            while (j >= 0 && miss_file_offs[j] > k_off) {
                miss_indices[j + 1]   = miss_indices[j];
                miss_file_offs[j + 1] = miss_file_offs[j];
                miss_sizes[j + 1]     = miss_sizes[j];
                miss_rates[j + 1]     = miss_rates[j];
                j--;
            }
            miss_indices[j + 1]   = k_idx;
            miss_file_offs[j + 1] = k_off;
            miss_sizes[j + 1]     = k_sz;
            miss_rates[j + 1]     = k_rt;
        }
    }

    *out_n_hits = n_hits;
    *out_n_misses = n_misses;
    return 0;
}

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
) {
    if (!a || layer_idx < 0 || layer_idx >= MAX_LAYERS || count < 0 || !out_jids || max_jids <= 0) {
        return -1;
    }
    if (count == 0) return 0;
    int fd = a->layer_fds[layer_idx];
    uint8_t *base_ptr = (uint8_t *)staging_base;
    int32_t n_jids = 0;

    /* Coalesce contiguous file+staging runs up to 8 MiB so all worker threads saturate USB4 NVMe bandwidth! */
    const size_t kMaxRunBytes = 8u << 20;
    for (int32_t i = 0; i < count; ) {
        int64_t run_foff = file_offs[i];
        uint64_t run_doff = dst_byte_offs[i];
        size_t run_bytes = sizes[i];
        int32_t run_len = 1;
        while (i + run_len < count) {
            int64_t next_foff = file_offs[i + run_len];
            uint64_t next_doff = dst_byte_offs[i + run_len];
            size_t next_sz = sizes[i + run_len];
            if (next_foff == run_foff + (int64_t)run_bytes
                && next_doff == run_doff + run_bytes
                && run_bytes + next_sz <= kMaxRunBytes) {
                run_bytes += next_sz;
                run_len++;
            } else {
                break;
            }
        }
        if (n_jids >= max_jids) {
            /* Drain already-submitted jobs before reporting error to leave workers clean */
            for (int32_t w = 0; w < n_jids; ++w) wait_job(a, out_jids[w]);
            return -1;
        }
        void *dst = base_ptr ? (void *)(base_ptr + run_doff) : NULL;
        int32_t jid = submit_job(a, fd, run_foff, dst, run_bytes, -1, layer_idx, 0);
        if (jid < 0) {
            /* Wait for earliest job to free a slot, then retry once */
            if (n_jids > 0) {
                wait_job(a, out_jids[0]);
                for (int32_t s = 1; s < n_jids; ++s) out_jids[s - 1] = out_jids[s];
                n_jids--;
                jid = submit_job(a, fd, run_foff, dst, run_bytes, -1, layer_idx, 0);
            }
            if (jid < 0) {
                for (int32_t w = 0; w < n_jids; ++w) wait_job(a, out_jids[w]);
                return -1;
            }
        }
        out_jids[n_jids++] = jid;
        a->reads += (uint64_t)run_len;
        a->transferred += (uint64_t)run_bytes;
        i += run_len;
    }
    return n_jids;
}

int arena_prefill_wait_batch(FastArenaRing *a, const int32_t *jids, int32_t n_jids) {
    if (!a) return -1;
    int first_err = 0;
    for (int32_t i = 0; i < n_jids; ++i) {
        int err = wait_job(a, jids[i]);
        if (err != 0 && first_err == 0) first_err = err;
    }
    return first_err;
}

uint64_t arena_prefill_layer_free_budget(const FastArenaRing *a, int layer_idx) {
    if (!a || !a->slab_base || layer_idx < 0 || layer_idx >= MAX_LAYERS) return 0ULL;
    uint64_t hcap = hot_capacity(a);
    if (a->used_bytes >= hcap) return 0ULL;
    uint64_t rem_global = hcap - a->used_bytes;
    double q = a->layer_quota[layer_idx];
    if ((double)a->layer_used[layer_idx] >= q) return 0ULL;
    uint64_t rem_layer = (uint64_t)(q - (double)a->layer_used[layer_idx]);
    return rem_global < rem_layer ? rem_global : rem_layer;
}

int arena_prefill_admit_if_free(
    FastArenaRing *a,
    int layer_idx,
    uint32_t expert_id,
    const void *src_bytes,
    uint32_t nbytes
) {
    if (!a || !a->slab_base || !src_bytes || layer_idx < 0 || layer_idx >= MAX_LAYERS) return 0;
    if (expert_id >= (uint32_t)a->layer_n_experts[layer_idx]) return 0;
    int32_t k = layer_idx * MAX_EXPERTS + (int32_t)expert_id;
    ExpertEntry *ent = &a->entries[k];
    if (ent->state != ST_ABSENT) return 0;
    uint8_t r = a->layer_rates[layer_idx][expert_id];
    uint32_t sz = a->layer_sizes[layer_idx][expert_id];
    if (sz == 0 || sz != nbytes) return 0;

    uint64_t hcap = hot_capacity(a);
    if (a->used_bytes + sz > hcap) return 0;
    if ((double)(a->layer_used[layer_idx] + sz) > a->layer_quota[layer_idx]) return 0;

    /* Strictly allocate from free slots/pages (never relocate existing ST_HOT entries that GPU may be reading). */
    uint64_t woff = 0;
    if (free_pop(a, r, &woff, k) != 0) {
        if (allocate_free_page_for_rate(a, r) != 0 || free_pop(a, r, &woff, k) != 0) {
            return 0;
        }
    }
    memcpy(a->slab_base + woff * 4ULL, src_bytes, sz);
    ent->word_off = woff;
    ent->nbytes = sz;
    ent->rate_id = r;
    ent->state = ST_HOT;
    ent->job_idx = -1;
    int tier = ent->seen_cnt < NUM_TIERS ? (int)ent->seen_cnt : (NUM_TIERS - 1);
    tier_push_tail(a, tier, k);
    a->used_bytes += sz;
    a->layer_used[layer_idx] += sz;
    return 1;
}
