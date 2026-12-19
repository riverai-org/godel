#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Suite500 D16 (`b0383_eevdf_lag_sched`): EEVDF lag-conserving virtual-deadline scheduler. */

enum {
  N_TASKS = 256,
  SEG_SZ = 512,
  ROUNDS = 4,
  STEPS = 10000
};

static const uint64_t INF_U64 = 0xffffffffffffffffULL;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t splitmix64(uint64_t x) {
  uint64_t z = x + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

typedef struct {
  uint64_t ve;
  uint64_t vd;
  uint64_t slice;
  uint64_t weight;
  int64_t lag_scaled;
  uint8_t runnable;
} EevdfTask;

typedef struct {
  uint64_t min_ve;
  uint64_t min_vd;
  uint32_t best_tid;
} SegNode;

typedef struct {
  EevdfTask tasks[N_TASKS];
  SegNode seg[SEG_SZ];
  uint64_t total_weight;
  int64_t v_load_sum;
  uint64_t v_base;
  uint64_t dispatches;
} EevdfSched;

static inline uint64_t eevdf_avg_vruntime(const EevdfSched *restrict s) {
  if (s->total_weight == 0ULL) return s->v_base;
  int64_t delta = s->v_load_sum / (int64_t)s->total_weight;
  if (delta >= 0) return s->v_base + (uint64_t)delta;
  uint64_t neg = (uint64_t)(-delta);
  return (s->v_base > neg) ? (s->v_base - neg) : 0ULL;
}

static void eevdf_update_seg(EevdfSched *restrict s, size_t tid) {
  size_t pos = N_TASKS + tid;
  EevdfTask t = s->tasks[tid];
  if (t.runnable == 1) s->seg[pos] = (SegNode){t.ve, t.vd, (uint32_t)tid};
  else s->seg[pos] = (SegNode){INF_U64, INF_U64, 0xffffffffU};
  while (pos > 1) {
    pos >>= 1;
    SegNode l = s->seg[pos << 1];
    SegNode r = s->seg[(pos << 1) | 1];
    uint64_t mve = (l.min_ve < r.min_ve) ? l.min_ve : r.min_ve;
    if (l.min_vd <= r.min_vd) s->seg[pos] = (SegNode){mve, l.min_vd, l.best_tid};
    else s->seg[pos] = (SegNode){mve, r.min_vd, r.best_tid};
  }
}

static size_t eevdf_pick(const EevdfSched *restrict s, uint64_t v_now) {
  size_t stack[32];
  size_t sp = 0;
  stack[sp++] = 1;
  uint64_t best_vd = INF_U64;
  size_t best_id = N_TASKS;
  while (sp > 0) {
    size_t idx = stack[--sp];
    SegNode nd = s->seg[idx];
    if (nd.min_ve > v_now || nd.min_vd >= best_vd) continue;
    if (idx >= N_TASKS) {
      size_t tid = idx - N_TASKS;
      if (nd.min_vd < best_vd || (nd.min_vd == best_vd && tid < best_id)) {
        best_vd = nd.min_vd;
        best_id = tid;
      }
    } else {
      size_t lc = idx << 1;
      size_t rc = lc | 1;
      if (s->seg[lc].min_vd <= s->seg[rc].min_vd) {
        stack[sp++] = rc;
        stack[sp++] = lc;
      } else {
        stack[sp++] = lc;
        stack[sp++] = rc;
      }
    }
  }
  if (best_id == N_TASKS && s->seg[1].best_tid != 0xffffffffU) return (size_t)s->seg[1].best_tid;
  return best_id;
}

static void eevdf_enqueue(EevdfSched *restrict s, size_t tid) {
  if (s->tasks[tid].runnable == 1) return;
  uint64_t v_now = eevdf_avg_vruntime(s);
  uint64_t w = s->tasks[tid].weight;
  int64_t shift = s->tasks[tid].lag_scaled / (int64_t)w;
  uint64_t ve = (shift >= 0) ? ((v_now > (uint64_t)shift) ? (v_now - (uint64_t)shift) : 0ULL)
                             : (v_now + (uint64_t)(-shift));
  uint64_t vslice = (s->tasks[tid].slice * 1024ULL) / w;
  s->tasks[tid].ve = ve;
  s->tasks[tid].vd = ve + vslice + 1ULL;
  s->tasks[tid].runnable = 1;
  s->total_weight += w;
  int64_t diff = (int64_t)(ve - s->v_base);
  s->v_load_sum = (int64_t)((uint64_t)s->v_load_sum + (uint64_t)diff * w);
  eevdf_update_seg(s, tid);
}

static void eevdf_dequeue(EevdfSched *restrict s, size_t tid) {
  if (s->tasks[tid].runnable == 0) return;
  uint64_t v_now = eevdf_avg_vruntime(s);
  uint64_t w = s->tasks[tid].weight;
  uint64_t ve = s->tasks[tid].ve;
  int64_t diff = (int64_t)(ve - s->v_base);
  s->v_load_sum = (int64_t)((uint64_t)s->v_load_sum - (uint64_t)diff * w);
  s->total_weight -= w;
  int64_t raw_lag = (int64_t)((v_now - ve) * w);
  int64_t cap = (int64_t)(s->tasks[tid].slice * 2048ULL);
  if (raw_lag > cap) s->tasks[tid].lag_scaled = cap;
  else if (raw_lag < -cap) s->tasks[tid].lag_scaled = -cap;
  else s->tasks[tid].lag_scaled = raw_lag;
  s->tasks[tid].runnable = 0;
  eevdf_update_seg(s, tid);
}

static void eevdf_charge(EevdfSched *restrict s, size_t tid, uint64_t exec_ns) {
  uint64_t w = s->tasks[tid].weight;
  uint64_t dv = (exec_ns * 1024ULL) / w + 1ULL;
  s->tasks[tid].ve += dv;
  uint64_t vslice = (s->tasks[tid].slice * 1024ULL) / w;
  s->tasks[tid].vd = s->tasks[tid].ve + vslice + 1ULL;
  s->v_load_sum = (int64_t)((uint64_t)s->v_load_sum + dv * w);
  s->dispatches++;
  eevdf_update_seg(s, tid);
}

static uint64_t run_eevdf_round(EevdfSched *restrict sched, uint64_t seed) {
  static const uint64_t weights[8] = {2048, 1536, 1024, 1024, 768, 512, 384, 256};
  static const uint64_t slices[4] = {250, 500, 1000, 2000};
  sched->total_weight = 0;
  sched->v_load_sum = 0;
  sched->v_base = 100000ULL;
  sched->dispatches = 0;
  for (size_t i = 0; i < SEG_SZ; i++) sched->seg[i] = (SegNode){INF_U64, INF_U64, 0xffffffffU};
  uint64_t rng = seed;
  for (size_t i = 0; i < N_TASKS; i++) {
    rng = splitmix64(rng);
    sched->tasks[i] = (EevdfTask){100000ULL, 100000ULL, slices[i & 3U], weights[i & 7U], 0, 0};
    if ((i & 3U) != 0U) eevdf_enqueue(sched, i);
  }
  uint64_t hash = 0xcbf29ce484222325ULL;
  for (size_t step = 0; step < STEPS; step++) {
    rng = splitmix64(rng);
    uint64_t v_now = eevdf_avg_vruntime(sched);
    size_t tid = eevdf_pick(sched, v_now);
    if (tid < N_TASKS) {
      uint64_t exec = ((rng >> 8) & 255ULL) + 32ULL;
      eevdf_charge(sched, tid, exec);
      if (((rng >> 18) & 7ULL) == 0ULL) eevdf_dequeue(sched, tid);
      hash = (hash ^ ((uint64_t)tid + sched->tasks[tid].vd + (uint64_t)step)) * 0x100000001b3ULL;
    }
    size_t wake = (size_t)(rng >> 24) & (N_TASKS - 1);
    if (sched->tasks[wake].runnable == 0) eevdf_enqueue(sched, wake);
  }
  return hash ^ eevdf_avg_vruntime(sched) ^ (sched->dispatches << 16) ^ sched->total_weight;
}

int main(void) {
  EevdfSched *sched = (EevdfSched *)calloc(1, sizeof(EevdfSched));
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0x7645566778899aabULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    uint64_t h = run_eevdf_round(sched, 0x76400001ULL + (uint64_t)r * 0x9e3779b9ULL);
    checksum = (checksum ^ h) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0383_eevdf_lag_sched checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(sched);
  return 0;
}
