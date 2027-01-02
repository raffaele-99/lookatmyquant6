/* Zero-dependency C11 2-tier Priority pthread pread Pool for Apple Silicon NVMe streaming.
 *
 * P0 critical demand batches strictly preempt P1 speculative lookahead prefetches.
 * ABA-free atomic job states (FREE -> QUEUED -> RUNNING -> DONE / CANCELLED) guarantee
 * stale lookahead jobs can be cancelled atomically without blocking critical P0 paths.
 */

#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <unistd.h>

#define PP_MAX_JOBS 512
#define PP_MAX_WORKERS 16

enum PPJobState {
    PP_FREE = 0,
    PP_QUEUED = 1,
    PP_RUNNING = 2,
    PP_DONE = 3,
    PP_CANCELLED = 4
};

typedef struct {
    int fd;
    int64_t file_off;
    void *dst_ptr;
    size_t nbytes;
    int priority; /* 0 = P0 critical demand, 1 = P1 speculative lookahead */
    atomic_int state;
    int err;
} PPJob;

typedef struct {
    int num_workers;
    int shutdown;
    pthread_t workers[PP_MAX_WORKERS];
    pthread_mutex_t mu;
    pthread_cond_t cv_work;
    pthread_cond_t cv_done;

    PPJob jobs[PP_MAX_JOBS];
    int32_t q0[PP_MAX_JOBS];
    int32_t q0_head, q0_tail, q0_cnt;
    int32_t q1[PP_MAX_JOBS];
    int32_t q1_head, q1_tail, q1_cnt;
    int32_t next_scan;
} PReadPool;

static int pread_exact(int fd, void *dst, size_t nbytes, int64_t off) {
    uint8_t *p = (uint8_t *)dst;
    size_t rem = nbytes;
    int64_t cur = off;
    while (rem > 0) {
        ssize_t r = pread(fd, p, rem, (off_t)cur);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
        if (r == 0) return -EIO;
        p += (size_t)r;
        cur += (int64_t)r;
        rem -= (size_t)r;
    }
    return 0;
}

static void *pp_worker_main(void *arg) {
    PReadPool *p = (PReadPool *)arg;
    for (;;) {
        int32_t jid = -1;
        pthread_mutex_lock(&p->mu);
        while (!p->shutdown && p->q0_cnt == 0 && p->q1_cnt == 0) {
            pthread_cond_wait(&p->cv_work, &p->mu);
        }
        if (p->shutdown && p->q0_cnt == 0 && p->q1_cnt == 0) {
            pthread_mutex_unlock(&p->mu);
            break;
        }
        if (p->q0_cnt > 0) {
            jid = p->q0[p->q0_head];
            p->q0_head = (p->q0_head + 1) % PP_MAX_JOBS;
            p->q0_cnt--;
        } else if (p->q1_cnt > 0) {
            jid = p->q1[p->q1_head];
            p->q1_head = (p->q1_head + 1) % PP_MAX_JOBS;
            p->q1_cnt--;
        }
        pthread_mutex_unlock(&p->mu);
        if (jid < 0) continue;

        PPJob *job = &p->jobs[jid];
        int expected = PP_QUEUED;
        if (!atomic_compare_exchange_strong_explicit(
                &job->state, &expected, PP_RUNNING, memory_order_acq_rel, memory_order_acquire)) {
            if (expected == PP_CANCELLED) {
                atomic_store_explicit(&job->state, PP_FREE, memory_order_release);
            }
            continue;
        }
        job->err = pread_exact(job->fd, job->dst_ptr, job->nbytes, job->file_off);
        atomic_store_explicit(&job->state, PP_DONE, memory_order_release);
        if (job->priority == 0) {
            pthread_mutex_lock(&p->mu);
            pthread_cond_broadcast(&p->cv_done);
            pthread_mutex_unlock(&p->mu);
        }
    }
    return NULL;
}

static int32_t pp_alloc_job(PReadPool *p) {
    for (int i = 0; i < PP_MAX_JOBS; ++i) {
        int32_t idx = (p->next_scan + i) % PP_MAX_JOBS;
        int expected = PP_FREE;
        if (atomic_compare_exchange_strong_explicit(
                &p->jobs[idx].state, &expected, PP_QUEUED, memory_order_acq_rel, memory_order_acquire)) {
            p->next_scan = (idx + 1) % PP_MAX_JOBS;
            return idx;
        }
    }
    return -1;
}

PReadPool *pp_create(int num_workers) {
    PReadPool *p = (PReadPool *)calloc(1, sizeof(PReadPool));
    if (!p) return NULL;
    p->num_workers = (num_workers < 1) ? 1 : ((num_workers > PP_MAX_WORKERS) ? PP_MAX_WORKERS : num_workers);
    for (int i = 0; i < PP_MAX_JOBS; ++i) {
        atomic_init(&p->jobs[i].state, PP_FREE);
    }
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv_work, NULL);
    pthread_cond_init(&p->cv_done, NULL);
    for (int w = 0; w < p->num_workers; ++w) {
        pthread_create(&p->workers[w], NULL, pp_worker_main, p);
    }
    return p;
}

void pp_drain_all(PReadPool *p) {
    if (!p) return;
    /* Cancel queued P1 jobs and spin/wait briefly for any running jobs to finish. */
    for (int i = 0; i < PP_MAX_JOBS; ++i) {
        int st = atomic_load_explicit(&p->jobs[i].state, memory_order_acquire);
        if (st == PP_QUEUED && p->jobs[i].priority == 1) {
            int exp = PP_QUEUED;
            atomic_compare_exchange_strong_explicit(
                &p->jobs[i].state, &exp, PP_CANCELLED, memory_order_acq_rel, memory_order_acquire);
        }
    }
    for (;;) {
        bool any_active = false;
        for (int i = 0; i < PP_MAX_JOBS; ++i) {
            int st = atomic_load_explicit(&p->jobs[i].state, memory_order_acquire);
            if (st == PP_DONE) {
                atomic_store_explicit(&p->jobs[i].state, PP_FREE, memory_order_release);
            } else if (st != PP_FREE) {
                any_active = true;
            }
        }
        if (!any_active) break;
        usleep(50);
    }
}

void pp_destroy(PReadPool *p) {
    if (!p) return;
    pp_drain_all(p);
    pthread_mutex_lock(&p->mu);
    p->shutdown = 1;
    pthread_cond_broadcast(&p->cv_work);
    pthread_mutex_unlock(&p->mu);
    for (int w = 0; w < p->num_workers; ++w) {
        pthread_join(p->workers[w], NULL);
    }
    pthread_mutex_destroy(&p->mu);
    pthread_cond_destroy(&p->cv_work);
    pthread_cond_destroy(&p->cv_done);
    free(p);
}

/* Offset-sorted synchronous P0 batch read across up to 8 workers + caller thread. */
int pp_read_batch_p0(
    PReadPool *p,
    const int32_t *fds,
    const int64_t *offs,
    const uint64_t *dst_ptrs,
    const uint64_t *nbytes,
    int32_t count
) {
    if (count <= 0) return 0;
    if (count == 1) {
        return pread_exact((int)fds[0], (void *)(uintptr_t)dst_ptrs[0], (size_t)nbytes[0], offs[0]);
    }
    int32_t order_stack[256];
    int32_t *order = (count <= 256) ? order_stack : (int32_t *)malloc((size_t)count * sizeof(int32_t));
    if (!order) return -ENOMEM;
    for (int32_t i = 0; i < count; ++i) order[i] = i;
    /* Insertion sort by (fd, file_off) ascending for monotonic NVMe LBA ordering. */
    for (int32_t i = 1; i < count; ++i) {
        int32_t key = order[i];
        int32_t kf = fds[key];
        int64_t ko = offs[key];
        int32_t j = i - 1;
        while (j >= 0 && (fds[order[j]] > kf || (fds[order[j]] == kf && offs[order[j]] > ko))) {
            order[j + 1] = order[j];
            j--;
        }
        order[j + 1] = key;
    }

    int err = 0;
    int32_t job_ids_stack[256];
    int32_t *job_ids = (count <= 256) ? job_ids_stack : (int32_t *)malloc((size_t)count * sizeof(int32_t));
    if (!job_ids) {
        if (order != order_stack) free(order);
        return -ENOMEM;
    }

    /* Submit indices [1..count-1] to P0 worker queue; caller executes index 0 directly! */
    int32_t n_sub = 0;
    int32_t inline_start = 1;
    pthread_mutex_lock(&p->mu);
    for (int32_t i = 1; i < count; ++i) {
        if (p->q0_cnt >= PP_MAX_JOBS - 1) {
            inline_start = i;
            break;
        }
        int32_t jid = pp_alloc_job(p);
        if (jid < 0) {
            inline_start = i;
            break;
        }
        int32_t idx = order[i];
        PPJob *job = &p->jobs[jid];
        job->fd = (int)fds[idx];
        job->file_off = offs[idx];
        job->dst_ptr = (void *)(uintptr_t)dst_ptrs[idx];
        job->nbytes = (size_t)nbytes[idx];
        job->priority = 0;
        job->err = 0;
        p->q0[p->q0_tail] = jid;
        p->q0_tail = (p->q0_tail + 1) % PP_MAX_JOBS;
        p->q0_cnt++;
        job_ids[n_sub++] = jid;
        inline_start = i + 1;
    }
    if (n_sub > 0) {
        pthread_cond_broadcast(&p->cv_work);
    }
    pthread_mutex_unlock(&p->mu);

    /* Execute first item (and any overflow beyond PP_MAX_JOBS) on caller thread. */
    int32_t i0 = order[0];
    int e0 = pread_exact((int)fds[i0], (void *)(uintptr_t)dst_ptrs[i0], (size_t)nbytes[i0], offs[i0]);
    if (e0 != 0 && err == 0) err = e0;
    for (int32_t i = inline_start; i < count; ++i) {
        int32_t idx = order[i];
        int ei = pread_exact((int)fds[idx], (void *)(uintptr_t)dst_ptrs[idx], (size_t)nbytes[idx], offs[idx]);
        if (ei != 0 && err == 0) err = ei;
    }

    /* Wait for all submitted P0 worker jobs. */
    for (int32_t s = 0; s < n_sub; ++s) {
        int32_t jid = job_ids[s];
        PPJob *job = &p->jobs[jid];
        if (atomic_load_explicit(&job->state, memory_order_acquire) != PP_DONE) {
            pthread_mutex_lock(&p->mu);
            while (atomic_load_explicit(&job->state, memory_order_acquire) != PP_DONE) {
                pthread_cond_wait(&p->cv_done, &p->mu);
            }
            pthread_mutex_unlock(&p->mu);
        }
        if (job->err != 0 && err == 0) err = job->err;
        atomic_store_explicit(&job->state, PP_FREE, memory_order_release);
    }

    if (job_ids != job_ids_stack) free(job_ids);
    if (order != order_stack) free(order);
    return err;
}

int32_t pp_submit_p1(PReadPool *p, int32_t fd, int64_t file_off, uint64_t dst_ptr, uint64_t nbytes) {
    if (!p || nbytes == 0) return -1;
    pthread_mutex_lock(&p->mu);
    if (p->q1_cnt >= PP_MAX_JOBS - 1) {
        pthread_mutex_unlock(&p->mu);
        return -1;
    }
    int32_t jid = pp_alloc_job(p);
    if (jid < 0) {
        pthread_mutex_unlock(&p->mu);
        return -1;
    }
    PPJob *job = &p->jobs[jid];
    job->fd = (int)fd;
    job->file_off = file_off;
    job->dst_ptr = (void *)(uintptr_t)dst_ptr;
    job->nbytes = (size_t)nbytes;
    job->priority = 1;
    job->err = 0;
    p->q1[p->q1_tail] = jid;
    p->q1_tail = (p->q1_tail + 1) % PP_MAX_JOBS;
    p->q1_cnt++;
    pthread_cond_signal(&p->cv_work);
    pthread_mutex_unlock(&p->mu);
    return jid;
}

int pp_poll_done(PReadPool *p, int32_t jid) {
    if (!p || jid < 0 || jid >= PP_MAX_JOBS) return 0;
    return atomic_load_explicit(&p->jobs[jid].state, memory_order_acquire) == PP_DONE ? 1 : 0;
}

int pp_wait_job(PReadPool *p, int32_t jid) {
    if (!p || jid < 0 || jid >= PP_MAX_JOBS) return -EINVAL;
    PPJob *job = &p->jobs[jid];
    while (atomic_load_explicit(&job->state, memory_order_acquire) != PP_DONE) {
        usleep(20);
    }
    int err = job->err;
    atomic_store_explicit(&job->state, PP_FREE, memory_order_release);
    return err;
}

/* Returns 1 if cancelled/reclaimed immediately (buffer safe), 0 if still running in kernel pread. */
int pp_try_cancel_or_reclaim(PReadPool *p, int32_t jid) {
    if (!p || jid < 0 || jid >= PP_MAX_JOBS) return 1;
    PPJob *job = &p->jobs[jid];
    int expected = PP_QUEUED;
    if (atomic_compare_exchange_strong_explicit(
            &job->state, &expected, PP_CANCELLED, memory_order_acq_rel, memory_order_acquire)) {
        return 1;
    }
    if (expected == PP_DONE) {
        atomic_store_explicit(&job->state, PP_FREE, memory_order_release);
        return 1;
    }
    if (expected == PP_FREE) {
        return 1;
    }
    return 0; /* PP_RUNNING: defer reclaim so P0 never stalls on a stale P1 read */
}
