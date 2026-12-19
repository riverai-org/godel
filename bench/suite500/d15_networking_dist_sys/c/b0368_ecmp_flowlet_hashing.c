#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum {
  N_LINKS = 32,
  ECMP_SLOTS = 1024,
  ECMP_MASK = 1023,
  FLOWLET_CAP = 4096,
  FLOWLET_MASK = 4095,
  N_PACKETS = 1048576
};
static const uint64_t FLOWLET_GAP_US = 500ULL;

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
  uint32_t tag;
  uint64_t last_ts;
  uint8_t port;
} FlowletSlot;

typedef struct {
  bool link_up[N_LINKS];
  uint32_t link_load[N_LINKS];
  uint64_t link_pkts[N_LINKS];
  uint8_t buckets[ECMP_SLOTS];
  FlowletSlot flowlets[FLOWLET_CAP];
  uint64_t flowlet_switches;
  uint64_t resilient_moves;
} EcmpFlowletSwitch;

static void set_link_state(EcmpFlowletSwitch *restrict sw, size_t link, bool up) {
  if (sw->link_up[link] == up) return;
  sw->link_up[link] = up;
  size_t active_cnt = 0;
  for (size_t l = 0; l < N_LINKS; l++) if (sw->link_up[l]) active_cnt++;
  if (active_cnt == 0) return;
  if (!up) {
    size_t rr = 0;
    for (size_t s = 0; s < ECMP_SLOTS; s++) {
      if (sw->buckets[s] == (uint8_t)link) {
        for (size_t k = 0; k < N_LINKS && !sw->link_up[rr]; k++) rr = (rr + 1) & (N_LINKS - 1);
        sw->buckets[s] = (uint8_t)rr;
        rr = (rr + 1) & (N_LINKS - 1);
        sw->resilient_moves++;
      }
    }
  } else {
    size_t target = ECMP_SLOTS / active_cnt;
    size_t counts[N_LINKS] = {0};
    for (size_t s = 0; s < ECMP_SLOTS; s++) counts[sw->buckets[s]]++;
    size_t claimed = 0;
    for (size_t s = 0; s < ECMP_SLOTS && claimed < target; s++) {
      size_t cur = sw->buckets[s];
      if (counts[cur] > target) {
        counts[cur]--;
        sw->buckets[s] = (uint8_t)link;
        claimed++;
        sw->resilient_moves++;
      }
    }
  }
}

static inline size_t route_packet(EcmpFlowletSwitch *restrict sw, uint64_t flow_hash,
                                  uint64_t now_us, uint32_t pkt_bytes) {
  size_t fidx = (size_t)flow_hash & FLOWLET_MASK;
  uint32_t tag = (uint32_t)(flow_hash >> 16);
  FlowletSlot *entry = &sw->flowlets[fidx];
  size_t out_port = entry->port;
  if (entry->tag == tag && sw->link_up[out_port] && (now_us - entry->last_ts) <= FLOWLET_GAP_US) {
    entry->last_ts = now_us;
  } else {
    size_t p1 = sw->buckets[(size_t)flow_hash & ECMP_MASK];
    size_t p2 = sw->buckets[(size_t)(flow_hash >> 10) & ECMP_MASK];
    out_port = (sw->link_load[p1] <= sw->link_load[p2]) ? p1 : p2;
    *entry = (FlowletSlot){tag, now_us, (uint8_t)out_port};
    sw->flowlet_switches++;
  }
  sw->link_load[out_port] += pkt_bytes;
  sw->link_pkts[out_port]++;
  return out_port;
}

int main(void) {
  EcmpFlowletSwitch *sw = (EcmpFlowletSwitch *)calloc(1, sizeof(EcmpFlowletSwitch));
  for (size_t l = 0; l < N_LINKS; l++) sw->link_up[l] = true;
  for (size_t s = 0; s < ECMP_SLOTS; s++) sw->buckets[s] = (uint8_t)(s % N_LINKS);

  uint64_t rng = 0x73700737ec300737ULL;
  uint64_t t0 = clock_ns();
  uint64_t now_us = 1000ULL;
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < N_PACKETS; i++) {
    rng = splitmix64(rng);
    now_us += (rng & 31ULL);
    if ((i & 32767) == 16384) {
      size_t victim = (i >> 15) & (N_LINKS - 1);
      set_link_state(sw, victim, false);
      set_link_state(sw, (victim + 5) & (N_LINKS - 1), true);
    }
    if ((i & 1023) == 0) {
      for (size_t l = 0; l < N_LINKS; l++) sw->link_load[l] >>= 1;
    }
    uint64_t flow_id = (rng >> 8) & 2047ULL;
    uint64_t fhash = splitmix64(flow_id ^ 0x517cc1b727220a95ULL);
    uint32_t pbytes = (uint32_t)(64ULL + ((rng >> 24) & 1023ULL));
    size_t port = route_packet(sw, fhash, now_us, pbytes);
    checksum = (checksum ^ ((uint64_t)port + (flow_id << 6))) * 0x100000001b3ULL;
  }
  uint64_t pkts_fold = 0;
  for (size_t l = 0; l < N_LINKS; l++) pkts_fold = (pkts_fold * 31ULL) ^ sw->link_pkts[l];
  checksum = (checksum ^ pkts_fold ^ sw->flowlet_switches ^ (sw->resilient_moves << 20)) * 0x100000001b3ULL;
  uint64_t t1 = clock_ns();

  printf("RESULT b0368_ecmp_flowlet_hashing checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(sw);
  return 0;
}
