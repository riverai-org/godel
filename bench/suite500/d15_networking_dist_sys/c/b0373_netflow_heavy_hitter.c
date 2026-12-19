#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { CACHE_CAP = 8192, CACHE_MASK = 8191, HH_K = 64, N_PACKETS = 524288 };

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
  uint64_t key;
  uint64_t bytes;
  uint32_t pkts;
  uint32_t last_ts;
  bool used;
} FlowRec;

typedef struct {
  uint64_t key;
  uint64_t bytes;
  uint64_t over_est;
  bool used;
} HeavySlot;

typedef struct {
  FlowRec cache[CACHE_CAP];
  HeavySlot hh[HH_K];
  uint64_t evictions;
  uint64_t exported_flows;
  uint64_t total_bytes;
} NetFlowCollector;

static inline void update_heavy_hitter(NetFlowCollector *restrict nf, uint64_t key, uint64_t pkt_bytes) {
  size_t min_i = 0, free_i = HH_K;
  uint64_t min_b = ~0ULL;
  HeavySlot *restrict hh = nf->hh;
  for (size_t i = 0; i < HH_K; i++) {
    if (hh[i].used) {
      if (hh[i].key == key) {
        hh[i].bytes += pkt_bytes;
        return;
      }
      if (hh[i].bytes < min_b) {
        min_b = hh[i].bytes;
        min_i = i;
      }
    } else if (free_i == HH_K) {
      free_i = i;
    }
  }
  if (free_i < HH_K) hh[free_i] = (HeavySlot){key, pkt_bytes, 0ULL, true};
  else hh[min_i] = (HeavySlot){key, min_b + pkt_bytes, min_b, true};
}

static inline uint64_t nf_ingest(NetFlowCollector *restrict nf, uint64_t key, uint64_t pkt_bytes, uint32_t ts) {
  nf->total_bytes += pkt_bytes;
  update_heavy_hitter(nf, key, pkt_bytes);
  size_t base = (size_t)((key * 0x9e3779b97f4a7c15ULL) >> 51) & CACHE_MASK;
  size_t victim_slot = base;
  uint32_t oldest_ts = 0xffffffffU;
  for (size_t p = 0; p < 4; p++) {
    size_t slot = (base + p) & CACHE_MASK;
    FlowRec *r = &nf->cache[slot];
    if (!r->used) {
      *r = (FlowRec){key, pkt_bytes, 1, ts, true};
      return pkt_bytes;
    }
    if (r->key == key) {
      r->bytes += pkt_bytes;
      r->pkts++;
      r->last_ts = ts;
      return r->bytes;
    }
    if (r->last_ts < oldest_ts) {
      oldest_ts = r->last_ts;
      victim_slot = slot;
    }
  }
  FlowRec evicted = nf->cache[victim_slot];
  nf->evictions++;
  nf->exported_flows++;
  nf->cache[victim_slot] = (FlowRec){key, pkt_bytes, 1, ts, true};
  return evicted.bytes ^ (uint64_t)evicted.pkts;
}

int main(void) {
  NetFlowCollector *nf = (NetFlowCollector *)calloc(1, sizeof(NetFlowCollector));
  uint64_t rng = 0x75000750f1000750ULL;

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < N_PACKETS; i++) {
    rng = splitmix64(rng);
    uint64_t band = rng & 15ULL;
    uint64_t flow_id;
    if (band < 6ULL) flow_id = (rng >> 8) & 31ULL;
    else if (band < 11ULL) flow_id = 32ULL + ((rng >> 8) & 511ULL);
    else flow_id = 544ULL + ((rng >> 8) & 65535ULL);
    uint64_t key = splitmix64(flow_id ^ 0x123456789abcdef0ULL);
    uint64_t pkt_bytes = 64ULL + ((rng >> 28) & 1455ULL);
    uint64_t out = nf_ingest(nf, key, pkt_bytes, (uint32_t)i);
    checksum = (checksum ^ out) * 0x100000001b3ULL;
  }
  uint64_t hh_fold = 0, active_flows = 0;
  for (size_t i = 0; i < HH_K; i++) {
    hh_fold = (hh_fold * 31ULL) ^ (nf->hh[i].key ^ nf->hh[i].bytes ^ (nf->hh[i].over_est << 8));
  }
  for (size_t i = 0; i < CACHE_CAP; i++) if (nf->cache[i].used) active_flows++;
  checksum = (checksum ^ hh_fold ^ nf->total_bytes ^ (nf->evictions << 16) ^ (active_flows << 32)) *
             0x100000001b3ULL;
  uint64_t t1 = clock_ns();

  printf("RESULT b0373_netflow_heavy_hitter checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(nf);
  return 0;
}
