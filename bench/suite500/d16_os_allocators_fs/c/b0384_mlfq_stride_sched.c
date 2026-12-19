#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Suite500 D16 (`b0384_mlfq_stride_sched`): Multi-level feedback queue and stride scheduler. */

enum {
  N_TASKS = 256,
  MLFQ_LEVELS = 4,
  Q_CAP = 512,
  Q_MASK = 511,
  ROUNDS = 28
};

static const uint64_t STRIDE_NUM = 1048576ULL;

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
  uint32_t ring[MLFQ_LEVELS * Q_CAP];
  size_t head[MLFQ_LEVELS];
  size_t tail[MLFQ_LEVELS];
  uint8_t level[N_TASKS];
  uint32_t allot_used[N_TASKS];
  uint8_t in_q[N_TASKS];
  uint64_t boosts;
  uint64_t demotions;
} MlfqSched;

static inline void mlfq_push(MlfqSched *restrict m, size_t lvl, uint32_t tid) {
  size_t t = m->tail[lvl]++;
  m->ring[lvl * Q_CAP + (t & Q_MASK)] = tid;
  m->in_q[tid] = 1;
}

static inline uint32_t mlfq_pop(MlfqSched *restrict m, size_t lvl) {
  size_t h = m->head[lvl]++;
  uint32_t tid = m->ring[lvl * Q_CAP + (h & Q_MASK)];
  m->in_q[tid] = 0;
  return tid;
}

static void mlfq_boost_all(MlfqSched *restrict m) {
  m->boosts++;
  for (size_t lvl = 1; lvl < MLFQ_LEVELS; lvl++) {
    while (m->head[lvl] != m->tail[lvl]) {
      uint32_t tid = mlfq_pop(m, lvl);
      m->level[tid] = 0;
      m->allot_used[tid] = 0;
      mlfq_push(m, 0, tid);
    }
  }
}

static uint64_t mlfq_run(MlfqSched *restrict m, uint64_t seed) {
  static const uint32_t quanta[4] = {10, 20, 40, 80};
  static const uint32_t allots[4] = {30, 80, 160, 1000000};
  for (size_t l = 0; l < MLFQ_LEVELS; l++) {
    m->head[l] = 0;
    m->tail[l] = 0;
  }
  m->boosts = 0;
  m->demotions = 0;
  for (size_t i = 0; i < N_TASKS; i++) {
    m->level[i] = 0;
    m->allot_used[i] = 0;
    m->in_q[i] = 0;
    mlfq_push(m, 0, (uint32_t)i);
  }
  uint64_t rng = seed;
  uint64_t hash = 0xcbf29ce484222325ULL;
  uint64_t clock_ms = 0, next_boost = 2000;
  for (size_t step = 0; step < 8000; step++) {
    rng = splitmix64(rng);
    size_t lvl = MLFQ_LEVELS;
    for (size_t l = 0; l < MLFQ_LEVELS; l++) {
      if (m->head[l] != m->tail[l]) { lvl = l; break; }
    }
    if (lvl == MLFQ_LEVELS) break;
    uint32_t tid = mlfq_pop(m, lvl);
    uint32_t q = quanta[lvl];
    uint32_t run_t = ((tid & 1U) == 0U) ? ((uint32_t)(rng >> 8) % q + 1U) : q;
    clock_ms += (uint64_t)run_t;
    m->allot_used[tid] += run_t;
    size_t next_lvl = lvl;
    if (m->allot_used[tid] >= allots[lvl] && lvl + 1 < MLFQ_LEVELS) {
      next_lvl = lvl + 1;
      m->allot_used[tid] = 0;
      m->demotions++;
    }
    m->level[tid] = (uint8_t)next_lvl;
    mlfq_push(m, next_lvl, tid);
    if (clock_ms >= next_boost) {
      mlfq_boost_all(m);
      next_boost = clock_ms + 2000ULL;
    }
    hash = (hash ^ ((uint64_t)tid + ((uint64_t)next_lvl << 12) + (uint64_t)run_t + (uint64_t)step)) *
           0x100000001b3ULL;
  }
  return hash ^ clock_ms ^ (m->demotions << 20) ^ (m->boosts << 40);
}

typedef struct {
  uint64_t pass;
  uint64_t stride;
  uint32_t tid;
} StrideItem;

static inline bool stride_less(StrideItem a, StrideItem b) {
  return (a.pass < b.pass) || (a.pass == b.pass && a.tid < b.tid);
}

static void stride_sift_down(StrideItem *restrict heap, size_t size, size_t i) {
  for (;;) {
    size_t l = (i << 1) + 1;
    if (l >= size) break;
    size_t best = l;
    size_t r = l + 1;
    if (r < size && stride_less(heap[r], heap[l])) best = r;
    if (stride_less(heap[best], heap[i])) {
      StrideItem tmp = heap[i];
      heap[i] = heap[best];
      heap[best] = tmp;
      i = best;
    } else {
      break;
    }
  }
}

static uint64_t stride_run(StrideItem *restrict heap, uint64_t seed) {
  uint64_t rng = seed;
  for (size_t i = 0; i < N_TASKS; i++) {
    rng = splitmix64(rng);
    uint64_t tickets = ((rng >> 8) & 127ULL) + 16ULL;
    heap[i] = (StrideItem){0ULL, STRIDE_NUM / tickets, (uint32_t)i};
  }
  for (size_t b = N_TASKS >> 1; b > 0; b--) stride_sift_down(heap, N_TASKS, b - 1);
  uint64_t hash = 0x517cc1b727220a95ULL;
  for (size_t step = 0; step < 12000; step++) {
    StrideItem top = heap[0];
    uint64_t next_pass = top.pass + top.stride;
    heap[0].pass = next_pass;
    stride_sift_down(heap, N_TASKS, 0);
    hash = (hash ^ ((uint64_t)top.tid + next_pass + (uint64_t)step)) * 0x100000001b3ULL;
  }
  return hash ^ heap[0].pass;
}

int main(void) {
  MlfqSched *mlfq = (MlfqSched *)calloc(1, sizeof(MlfqSched));
  StrideItem *heap = (StrideItem *)malloc(N_TASKS * sizeof(StrideItem));
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0x7651122334455667ULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    uint64_t s = 0x76500001ULL + (uint64_t)r * 0x9e3779b9ULL;
    uint64_t h1 = mlfq_run(mlfq, s);
    uint64_t h2 = stride_run(heap, s ^ 0xabcdefULL);
    checksum = (checksum ^ h1 ^ (h2 * 3ULL)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0384_mlfq_stride_sched checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(heap);
  free(mlfq);
  return 0;
}
