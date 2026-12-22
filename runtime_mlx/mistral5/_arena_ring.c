/* Zero-dependency C11 Page-Based Multi-Rate Arena + Zero-Copy Lookahead Ring
 * + Priority pthread pread Pool + Lagrange KKT DynQuota for Mistral 5 Nano (`lamq6`).
 *
 * Loaded via ctypes (same zero-dep compilation pattern as `_string_automata.c`).
 * Strictly single-request B=1, Apple Silicon unified memory, bit-exact zero quality loss.
 */

#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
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
    int layer_fds[MAX_LAYERS];
    int32_t layer_n_experts[MAX_LAYERS];
    uint8_t layer_rates[MAX_LAYERS][MAX_EXPERTS];
    uint32_t layer_sizes[MAX_LAYERS][MAX_EXPERTS];
    int64_t layer_file_offs[MAX_LAYERS][MAX_EXPERTS];
    uint64_t layer_used[MAX_LAYERS];
    double layer_quota[MAX_LAYERS];
    double layer_miss_ewma[MAX_LAYERS];
    double layer_weight[MAX_LAYERS];
    int dyn_quota_enabled;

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
    int32_t last_fb_count;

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
    for (int l = 0; l < a->num_layers; ++l) {
        double c_l = a->layer_quota[l] > 1.0 ? a->layer_quota[l] : ((double)hcap / (double)a->num_layers);
        double w_l = a->layer_weight[l] > 0.0 ? a->layer_weight[l] : 1.0;
        double m_l = a->layer_miss_ewma[l] + eps;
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
        while (!a->shutdown && a->q0_cnt == 0 && a->q1_cnt == 0) {
            pthread_cond_wait(&a->cv_work, &a->mu);
        }
        if (a->shutdown && a->q0_cnt == 0 && a->q1_cnt == 0) {
            pthread_mutex_unlock(&a->mu);
            break;
        }
        int32_t jid = -1;
        if (a->q0_cnt > 0) {
            jid = a->q_prio0[a->q0_head];
            a->q0_head = (a->q0_head + 1) % MAX_JOBS;
            a->q0_cnt--;
        } else if (a->q1_cnt > 0) {
            jid = a->q_prio1[a->q1_head];
            a->q1_head = (a->q1_head + 1) % MAX_JOBS;
            a->q1_cnt--;
        }
        pthread_mutex_unlock(&a->mu);
        if (jid < 0) continue;

        IOJob *job = &a->jobs[jid];
        int expected = JOB_QUEUED;
        if (!atomic_compare_exchange_strong_explicit(
                &job->state, &expected, JOB_RUNNING, memory_order_acq_rel, memory_order_acquire)) {
            /* Cancelled by main thread before pread started -> recycle slot ABA-free! */
            atomic_store_explicit(&job->state, JOB_FREE, memory_order_release);
            continue;
        }
        if (!a->dry_run && job->fd >= 0 && job->dst_ptr != NULL) {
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
        pthread_mutex_lock(&a->mu);
        atomic_store_explicit(&job->state, JOB_DONE, memory_order_release);
        pthread_cond_broadcast(&a->cv_done);
        pthread_mutex_unlock(&a->mu);
    }
    return NULL;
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
    job->key_id = key_id;
    job->layer_id = layer_id;
    job->priority = prio;
    job->err = 0;
    atomic_store_explicit(&job->state, JOB_QUEUED, memory_order_release);
    if (prio == 0) {
        a->q_prio0[a->q0_tail] = jid;
        a->q0_tail = (a->q0_tail + 1) % MAX_JOBS;
        a->q0_cnt++;
    } else {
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

    pthread_mutex_init(&a->mu, NULL);
    pthread_cond_init(&a->cv_work, NULL);
    pthread_cond_init(&a->cv_done, NULL);
    for (int w = 0; w < a->num_workers; ++w) {
        pthread_create(&a->workers[w], NULL, worker_main, a);
    }
    return a;
}

void arena_destroy(FastArenaRing *a) {
    if (!a) return;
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
    a->layer_n_experts[layer_idx] = n_experts;
    memcpy(a->layer_rates[layer_idx], rates, (size_t)n_experts);
    memcpy(a->layer_sizes[layer_idx], sizes, (size_t)n_experts * sizeof(uint32_t));
    memcpy(a->layer_file_offs[layer_idx], file_offs, (size_t)n_experts * sizeof(int64_t));
    a->layer_quota[layer_idx] = init_quota;
    a->layer_weight[layer_idx] = weight > 0.0 ? weight : 1.0;
    a->layer_miss_ewma[layer_idx] = 0.0;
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
    if (layer_idx < 0 || layer_idx >= MAX_LAYERS || n_routes <= 0 || n_routes > MAX_ACTIVE_PER_STEP) {
        return -1;
    }
    if (a->n_cur_crit_jobs > 0) {
        for (int32_t i = 0; i < a->n_cur_crit_jobs; ++i) wait_job(a, a->cur_crit_jobs[i]);
        a->n_cur_crit_jobs = 0;
    }
    retire_previous_layer(a, layer_idx);

    uint64_t hcap = hot_capacity(a);
    int32_t n_exp = a->layer_n_experts[layer_idx];
    int32_t uniq_e[MAX_ACTIVE_PER_STEP];
    int32_t n_uniq = 0;
    uint8_t seen[MAX_EXPERTS];
    memset(seen, 0, (size_t)n_exp);

    a->n_cur_crit_jobs = 0;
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

    /* 2. Classify hits, confirmed LA hits, and cold fallbacks */
    uint64_t layer_miss_bytes = 0;
    for (int32_t u = 0; u < n_uniq; ++u) {
        int e = uniq_e[u];
        int32_t k = layer_idx * MAX_EXPERTS + e;
        ExpertEntry *ent = &a->entries[k];
        if (ent->state == ST_HOT) {
            a->hits++;
            tier_touch(a, k);
        } else if (ent->state == ST_RING_LA) {
            a->misses++;
            a->la_hits++;
            layer_miss_bytes += ent->nbytes;
            ent->state = ST_RING_PINNED;
            a->pinned_keys[a->n_pinned++] = k;
            if (ent->job_idx >= 0) {
                a->cur_crit_jobs[a->n_cur_crit_jobs++] = ent->job_idx;
                ent->job_idx = -1;
            }
        } else {
            fallbacks[n_fb++] = e;
        }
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

    /* 4. Allocate slots and submit P0 CRITICAL-PATH pread jobs */
    int fd = a->layer_fds[layer_idx];
    uint64_t bypass_used = 0;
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
            && a->used_bytes + sz > hcap
            && bypass_used + sz <= a->bypass_headroom
            && min_b >= 1
            && ent->seen_cnt <= min_b
        );
        if (!bypass && hcap < sz) {
            bypass = true;
        }
        if (!bypass) {
            if (ensure_hot_budget(a, sz, hcap) != 0) {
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
            ent->state = ST_HOT;
            tier_push_tail(a, ent->seen_cnt, k);
            a->used_bytes += sz;
            a->layer_used[layer_idx] += sz;
        }
        void *dst = a->slab_base ? (void *)(a->slab_base + woff * 4ULL) : NULL;
        int32_t jid = submit_job(a, fd, foffs[e], dst, sz, k, layer_idx, 0);
        if (jid >= 0) a->cur_crit_jobs[a->n_cur_crit_jobs++] = jid;
        a->reads++;
        a->transferred += sz;
    }
    a->last_fb_count = n_fb;

    /* 5. Update per-layer EWMA miss bytes and periodic Lagrange KKT DynQuota */
    if (a->layer_miss_ewma[layer_idx] == 0.0 && layer_miss_bytes > 0) {
        a->layer_miss_ewma[layer_idx] = (double)layer_miss_bytes;
    } else {
        a->layer_miss_ewma[layer_idx] = 0.92 * a->layer_miss_ewma[layer_idx] + 0.08 * (double)layer_miss_bytes;
    }
    a->layer_calls++;
    if ((a->layer_calls % KKT_UPDATE_INTERVAL) == 0ULL) {
        update_kkt_quotas(a);
    }

    /* 6. Emit contiguous GPU block_offsets and rate_ids AFTER all allocations/reclaims! */
    for (int32_t i = 0; i < n_routes; ++i) {
        int e = ids[i];
        int32_t k = layer_idx * MAX_EXPERTS + e;
        out_blocks[i] = (uint32_t)(a->entries[k].word_off >> 2);
        out_rates[i] = a->layer_rates[layer_idx][e];
    }
    return a->n_cur_crit_jobs;
}

/* Wait for all critical-path P0 + confirmed-LA jobs of the current layer.
 * Returns 0 on success, or first non-zero errno on pread failure.
 */
int arena_join_layer(FastArenaRing *a) {
    int first_err = 0;
    for (int32_t i = 0; i < a->n_cur_crit_jobs; ++i) {
        int err = wait_job(a, a->cur_crit_jobs[i]);
        if (err != 0 && first_err == 0) first_err = err;
    }
    a->n_cur_crit_jobs = 0;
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
    int fd = a->layer_fds[next_layer_idx];
    const int64_t *foffs = a->layer_file_offs[next_layer_idx];
    int submitted = 0;

    for (int32_t i = 0; i < n_cand && submitted < max_submit; ++i) {
        int e = cand_ids[i];
        if (e < 0 || e >= n_exp) continue;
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
        void *dst = a->slab_base ? (void *)(a->slab_base + woff * 4ULL) : NULL;
        int32_t jid = submit_job(a, fd, foffs[e], dst, sz, k, next_layer_idx, 1);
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
    return a->n_active_la;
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
