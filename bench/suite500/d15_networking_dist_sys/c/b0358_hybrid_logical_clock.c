#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { N_NODES = 64, MSG_RING = 2048, MSG_MASK = 2047, N_STEPS = 1048576 };
static const uint64_t MAX_DRIFT = 5000ULL;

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

static inline uint64_t hlc_pack(uint64_t l, uint32_t c) {
  return (l << 16) | ((uint64_t)c & 0xffffULL);
}

typedef struct {
  uint64_t hlc_l[N_NODES];
  uint32_t hlc_c[N_NODES];
  int64_t clock_skew[N_NODES];
  uint8_t msg_dst[MSG_RING];
  uint64_t msg_l[MSG_RING];
  uint32_t msg_c[MSG_RING];
  size_t msg_head;
  size_t msg_tail;
  uint64_t drift_rejects;
  uint64_t causal_violations;
  uint32_t max_logical;
} HlcCluster;

static inline uint64_t node_pt(const HlcCluster *restrict cl, size_t n, uint64_t true_time) {
  int64_t t = (int64_t)true_time + cl->clock_skew[n];
  return (t > 0) ? (uint64_t)t : 1ULL;
}

static inline uint64_t local_or_send(HlcCluster *restrict cl, size_t n, uint64_t true_time) {
  uint64_t pt = node_pt(cl, n, true_time);
  uint64_t old_l = cl->hlc_l[n];
  if (pt > old_l) {
    cl->hlc_l[n] = pt;
    cl->hlc_c[n] = 0;
  } else {
    uint32_t nc = cl->hlc_c[n] + 1U;
    cl->hlc_c[n] = nc;
    if (nc > cl->max_logical) cl->max_logical = nc;
  }
  return hlc_pack(cl->hlc_l[n], cl->hlc_c[n]);
}

static inline uint64_t recv_event(HlcCluster *restrict cl, size_t n, uint64_t true_time,
                                  uint64_t ml, uint32_t mc) {
  uint64_t pt = node_pt(cl, n, true_time);
  if (ml > pt + MAX_DRIFT) {
    cl->drift_rejects++;
    return 0ULL;
  }
  uint64_t old_l = cl->hlc_l[n];
  uint32_t old_c = cl->hlc_c[n];
  uint64_t prev_ts = hlc_pack(old_l, old_c);
  uint64_t msg_ts = hlc_pack(ml, mc);
  uint64_t new_l = old_l;
  if (ml > new_l) new_l = ml;
  if (pt > new_l) new_l = pt;
  uint32_t new_c = 0;
  if (new_l == old_l && new_l == ml) {
    new_c = ((old_c > mc) ? old_c : mc) + 1U;
  } else if (new_l == old_l) {
    new_c = old_c + 1U;
  } else if (new_l == ml) {
    new_c = mc + 1U;
  }
  cl->hlc_l[n] = new_l;
  cl->hlc_c[n] = new_c;
  if (new_c > cl->max_logical) cl->max_logical = new_c;
  uint64_t cur_ts = hlc_pack(new_l, new_c);
  if (cur_ts <= prev_ts || cur_ts <= msg_ts) cl->causal_violations++;
  return cur_ts;
}

int main(void) {
  HlcCluster *cl = (HlcCluster *)calloc(1, sizeof(HlcCluster));
  uint64_t seed = 0x07171234abcd5678ULL;
  for (size_t i = 0; i < N_NODES; i++) {
    seed = splitmix64(seed);
    cl->hlc_l[i] = 100000ULL;
    cl->clock_skew[i] = (int64_t)(seed & 4095ULL) - 2048LL;
  }

  uint64_t rng = 0x71700717cafe0717ULL;
  uint64_t t0 = clock_ns();
  uint64_t true_time = 100000ULL;
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t step = 0; step < N_STEPS; step++) {
    rng = splitmix64(rng);
    true_time += (rng & 3ULL);
    size_t src = (size_t)(rng >> 8) & (N_NODES - 1);
    uint64_t kind = (rng >> 16) & 3ULL;
    if (kind == 0ULL) {
      uint64_t ts = local_or_send(cl, src, true_time);
      checksum = (checksum ^ ts) * 0x100000001b3ULL;
    } else if (kind < 3ULL) {
      uint64_t ts = local_or_send(cl, src, true_time);
      size_t dst = (size_t)(rng >> 24) & (N_NODES - 1);
      size_t next_tail = (cl->msg_tail + 1) & MSG_MASK;
      if (next_tail != cl->msg_head) {
        cl->msg_dst[cl->msg_tail] = (uint8_t)dst;
        cl->msg_l[cl->msg_tail] = cl->hlc_l[src];
        cl->msg_c[cl->msg_tail] = cl->hlc_c[src];
        cl->msg_tail = next_tail;
      }
      checksum = (checksum ^ ts) * 0x100000001b3ULL;
    } else if (cl->msg_head != cl->msg_tail) {
      size_t h = cl->msg_head;
      size_t dst = cl->msg_dst[h];
      uint64_t ml = cl->msg_l[h];
      uint32_t mc = cl->msg_c[h];
      cl->msg_head = (h + 1) & MSG_MASK;
      uint64_t ts = recv_event(cl, dst, true_time, ml, mc);
      checksum = (checksum ^ ts) * 0x100000001b3ULL;
    }
    if ((step & 16383) == 0) {
      size_t victim = (step >> 14) & (N_NODES - 1);
      cl->clock_skew[victim] += 150LL;
    }
  }
  uint64_t min_hlc = 0xffffffffffffffffULL;
  for (size_t n = 0; n < N_NODES; n++) {
    uint64_t ts = hlc_pack(cl->hlc_l[n], cl->hlc_c[n]);
    if (ts < min_hlc) min_hlc = ts;
    checksum = (checksum ^ ts) * 0x100000001b3ULL;
  }
  checksum = (checksum ^ min_hlc ^ cl->drift_rejects ^ cl->causal_violations ^
              ((uint64_t)cl->max_logical << 16)) * 0x100000001b3ULL;
  uint64_t t1 = clock_ns();

  printf("RESULT b0358_hybrid_logical_clock checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(cl);
  return 0;
}
