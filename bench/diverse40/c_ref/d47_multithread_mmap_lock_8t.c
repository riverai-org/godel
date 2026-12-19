#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum {
  NTHREADS = 8,
  N_JOBS = 80,
  JOBS_PER_THREAD = 10,
  ITERS_PER_JOB = 15,
  SMALL_WORDS = 20480,
  LARGE_WORDS = 40960
};

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t splitmix64(uint64_t z) {
  z += 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

typedef struct {
  uint64_t *out_base;
  size_t lo;
  size_t hi;
} WorkerArg;

static uint64_t *fill_small(uint64_t seed, const uint64_t *restrict prev) {
  uint64_t *v = (uint64_t *)malloc(SMALL_WORDS * sizeof(uint64_t));
  if (!v) abort();
  uint64_t st = seed;
  for (size_t i = 0; i < SMALL_WORDS; i++) {
    st = (st * 0xbf58476d1ce4e5b9ULL + (uint64_t)i) ^ (prev[i] >> 7);
    v[i] = st;
  }
  return v;
}

static uint64_t *fill_large(uint64_t seed,
                            const uint64_t *restrict cur_s,
                            const uint64_t *restrict prev_s) {
  uint64_t *v = (uint64_t *)malloc(LARGE_WORDS * sizeof(uint64_t));
  if (!v) abort();
  for (size_t i = 0; i < SMALL_WORDS; i++) {
    uint64_t a = cur_s[i];
    uint64_t b = prev_s[i];
    v[i * 2] = (a + (b >> 5)) ^ seed;
    v[i * 2 + 1] = (b * 3ULL + (a >> 3)) ^ ((uint64_t)i * 0x9e3779b97f4a7c15ULL);
  }
  return v;
}

static uint64_t worker_job(uint64_t jid) {
  uint64_t *prev_s = (uint64_t *)malloc(SMALL_WORDS * sizeof(uint64_t));
  if (!prev_s) abort();
  uint64_t rng = splitmix64(0x47110c0000000000ULL ^ (jid * 0x9e3779b97f4a7c15ULL));
  for (size_t i = 0; i < SMALL_WORDS; i++) {
    rng = splitmix64(rng + (uint64_t)i);
    prev_s[i] = rng;
  }
  uint64_t acc = 0xcbf29ce484222325ULL ^ (jid * 0x517cc1b727220a95ULL);
  for (size_t it = 0; it < ITERS_PER_JOB; it++) {
    uint64_t seed = splitmix64(acc ^ (jid << 32) ^ (uint64_t)it);
    uint64_t *cur_s = fill_small(seed, prev_s);
    uint64_t *cur_l = fill_large(seed ^ 0x123456789abcdef0ULL, cur_s, prev_s);
    uint64_t sum_v = 0, xor_v = 0;
    for (size_t i = 0; i < LARGE_WORDS; i++) {
      uint64_t x = cur_l[i];
      sum_v += x;
      xor_v ^= (x >> 13);
    }
    acc = (acc ^ sum_v ^ (xor_v << 7)) * 0x100000001b3ULL;
    free(cur_l);
    free(prev_s);
    prev_s = cur_s;
  }
  free(prev_s);
  return acc;
}

static void *worker_entry(void *argp) {
  WorkerArg *wa = (WorkerArg *)argp;
  for (size_t j = wa->lo; j < wa->hi; j++) {
    wa->out_base[j] = worker_job((uint64_t)j);
  }
  return NULL;
}

int main(void) {
  uint64_t out_slots[N_JOBS] = {0};
  WorkerArg args[NTHREADS];
  pthread_t threads[NTHREADS];
  uint64_t t0 = clock_ns();
  for (size_t t = 0; t < NTHREADS; t++) {
    args[t].out_base = out_slots;
    args[t].lo = t * JOBS_PER_THREAD;
    args[t].hi = (t + 1) * JOBS_PER_THREAD;
    if (pthread_create(&threads[t], NULL, worker_entry, &args[t]) != 0) abort();
  }
  for (size_t t = 0; t < NTHREADS; t++) {
    if (pthread_join(threads[t], NULL) != 0) abort();
  }
  uint64_t t1 = clock_ns();
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t j = 0; j < N_JOBS; j++) {
    h = (h ^ out_slots[j] ^ (uint64_t)j) * 0x100000001b3ULL;
  }
  printf("RESULT d47_multithread_mmap_lock_8t checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  return 0;
}
