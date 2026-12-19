#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { N_BACKENDS = 128, RING_CAP = 1024, RING_MASK = 1023, N_REQUESTS = 1048576 };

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

static inline uint64_t decay_weight(uint64_t dt) {
  if (dt >= 8192ULL) return 0ULL;
  return 262144ULL / (256ULL + dt);
}

typedef struct {
  uint64_t ewma_rtt[N_BACKENDS];
  uint64_t last_ts[N_BACKENDS];
  uint32_t inflight[N_BACKENDS];
  uint32_t base_lat[N_BACKENDS];
  uint64_t dispatched[N_BACKENDS];
  uint16_t comp_backend[RING_CAP];
  uint64_t comp_done_ts[RING_CAP];
  uint32_t comp_rtt[RING_CAP];
  size_t comp_head;
  size_t comp_tail;
} P2cEwmaLb;

static inline void observe_rtt(P2cEwmaLb *restrict lb, size_t b, uint64_t now, uint64_t rtt) {
  uint64_t dt = (now > lb->last_ts[b]) ? (now - lb->last_ts[b]) : 0ULL;
  uint64_t w = decay_weight(dt);
  uint64_t scaled_rtt = rtt << 4;
  uint64_t old = lb->ewma_rtt[b];
  lb->ewma_rtt[b] = ((old * w) + (scaled_rtt * (1024ULL - w))) >> 10;
  lb->last_ts[b] = now;
}

static inline uint64_t load_score(const P2cEwmaLb *restrict lb, size_t b, uint64_t now) {
  uint64_t dt = (now > lb->last_ts[b]) ? (now - lb->last_ts[b]) : 0ULL;
  uint64_t w = decay_weight(dt);
  uint64_t decayed = (lb->ewma_rtt[b] * w) >> 10;
  uint64_t cost = (decayed > 16ULL) ? decayed : 16ULL;
  return cost * ((uint64_t)lb->inflight[b] + 1ULL);
}

static inline uint64_t retire_ready(P2cEwmaLb *restrict lb, uint64_t now) {
  uint64_t retired = 0;
  for (size_t g = 0; g < 16 && lb->comp_head != lb->comp_tail; g++) {
    size_t h = lb->comp_head;
    if (lb->comp_done_ts[h] > now) break;
    size_t b = lb->comp_backend[h];
    if (lb->inflight[b] > 0) lb->inflight[b]--;
    observe_rtt(lb, b, now, lb->comp_rtt[h]);
    lb->comp_head = (h + 1) & RING_MASK;
    retired++;
  }
  return retired;
}

static inline size_t pick_and_dispatch(P2cEwmaLb *restrict lb, uint64_t now, size_t c1, size_t c2,
                                       uint32_t jitter, size_t degrade_mask) {
  uint64_t s1 = load_score(lb, c1, now);
  uint64_t s2 = load_score(lb, c2, now);
  size_t chosen = (s1 <= s2) ? c1 : c2;
  lb->inflight[chosen]++;
  lb->dispatched[chosen]++;
  uint32_t rtt = lb->base_lat[chosen] + jitter + lb->inflight[chosen] * 45U;
  if ((chosen & 15) == degrade_mask) rtt += 2400U;
  size_t next_tail = (lb->comp_tail + 1) & RING_MASK;
  if (next_tail == lb->comp_head) {
    size_t h = lb->comp_head;
    size_t ob = lb->comp_backend[h];
    if (lb->inflight[ob] > 0) lb->inflight[ob]--;
    observe_rtt(lb, ob, now, lb->comp_rtt[h]);
    lb->comp_head = (h + 1) & RING_MASK;
  }
  lb->comp_backend[lb->comp_tail] = (uint16_t)chosen;
  lb->comp_done_ts[lb->comp_tail] = now + (uint64_t)rtt;
  lb->comp_rtt[lb->comp_tail] = rtt;
  lb->comp_tail = next_tail;
  return chosen;
}

int main(void) {
  P2cEwmaLb *lb = (P2cEwmaLb *)calloc(1, sizeof(P2cEwmaLb));
  uint64_t seed = 0x0709e11a12345678ULL;
  for (size_t i = 0; i < N_BACKENDS; i++) {
    seed = splitmix64(seed);
    uint32_t lat = (uint32_t)(200ULL + (seed & 511ULL));
    lb->base_lat[i] = lat;
    lb->ewma_rtt[i] = ((uint64_t)lat) << 4;
  }

  uint64_t rng = 0x70900709beef0709ULL;
  uint64_t t0 = clock_ns();
  uint64_t now = 0, total_ret = 0;
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < N_REQUESTS; i++) {
    rng = splitmix64(rng);
    now += 4ULL + (rng & 15ULL);
    total_ret += retire_ready(lb, now);
    size_t c1 = (size_t)(rng >> 8) & (N_BACKENDS - 1);
    size_t c2 = (size_t)(rng >> 16) & (N_BACKENDS - 1);
    if (c2 == c1) c2 = (c1 + 1) & (N_BACKENDS - 1);
    uint32_t jitter = (uint32_t)((rng >> 24) & 127ULL);
    size_t degrade_mask = (i >> 16) & 15;
    size_t chosen = pick_and_dispatch(lb, now, c1, c2, jitter, degrade_mask);
    checksum = (checksum ^ ((uint64_t)chosen + (lb->ewma_rtt[chosen] >> 4))) * 0x100000001b3ULL;
  }
  for (size_t b = 0; b < N_BACKENDS; b++) {
    checksum = (checksum ^ (lb->dispatched[b] * ((uint64_t)b + 1ULL)) ^ lb->ewma_rtt[b]) * 0x100000001b3ULL;
  }
  checksum ^= total_ret;
  uint64_t t1 = clock_ns();

  printf("RESULT b0353_p2c_ewma_load_balancer checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(lb);
  return 0;
}
