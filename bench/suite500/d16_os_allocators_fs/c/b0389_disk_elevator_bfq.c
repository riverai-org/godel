#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Suite500 D16 (`b0389_disk_elevator_bfq`): Disk elevator `C-LOOK` and BFQ I/O scheduler. */

enum {
  N_BIOS = 512,
  N_QUEUES = 16,
  Q_CAP = 64,
  ROUNDS = 480
};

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
  uint32_t sector;
  uint16_t sectors;
  uint16_t qid;
  uint8_t dispatched;
} BioReq;

typedef struct {
  uint32_t weight;
  uint32_t budget;
  uint64_t vstart;
  uint64_t vfinish;
  size_t head;
  size_t tail;
  uint64_t served_sectors;
} BfqQueue;

typedef struct {
  BioReq bios[N_BIOS];
  uint32_t order[N_BIOS];
  BfqQueue queues[N_QUEUES];
  uint32_t q_items[N_QUEUES * Q_CAP];
} IoSchedBench;

static void gen_bios(IoSchedBench *restrict b, uint64_t seed) {
  uint64_t rng = seed;
  for (size_t i = 0; i < N_BIOS; i++) {
    rng = splitmix64(rng);
    uint32_t sec = (uint32_t)(rng >> 8) & 0x000fffffU;
    uint16_t len = (uint16_t)(((uint16_t)(rng >> 28) & 31U) + 1U);
    uint16_t q = (uint16_t)((uint16_t)(rng >> 34) & (N_QUEUES - 1));
    b->bios[i] = (BioReq){sec, len, q, 0};
    b->order[i] = (uint32_t)i;
  }
}

static void sort_by_sector(IoSchedBench *restrict b) {
  static const size_t gaps[6] = {132, 57, 23, 10, 4, 1};
  for (size_t g = 0; g < 6; g++) {
    size_t gap = gaps[g];
    for (size_t i = gap; i < N_BIOS; i++) {
      uint32_t key_id = b->order[i];
      uint32_t key_sec = b->bios[key_id].sector;
      size_t j = i;
      while (j >= gap && b->bios[b->order[j - gap]].sector > key_sec) {
        b->order[j] = b->order[j - gap];
        j -= gap;
      }
      b->order[j] = key_id;
    }
  }
}

static uint64_t run_clook(IoSchedBench *restrict s, uint32_t start_head) {
  sort_by_sector(s);
  size_t pivot = N_BIOS;
  for (size_t i = 0; i < N_BIOS; i++) {
    if (s->bios[s->order[i]].sector >= start_head) {
      pivot = i;
      break;
    }
  }
  uint32_t head = start_head;
  uint64_t total_seek = 0;
  uint64_t hash = 0xcbf29ce484222325ULL;
  for (size_t step = 0; step < N_BIOS; step++) {
    size_t idx = (pivot + step) % N_BIOS;
    uint32_t id = s->order[idx];
    BioReq b = s->bios[id];
    uint32_t dist = (b.sector >= head) ? (b.sector - head) : (head - b.sector);
    total_seek += (uint64_t)dist;
    head = b.sector + (uint32_t)b.sectors;
    hash = (hash ^ ((uint64_t)id + ((uint64_t)b.sector << 10))) * 0x100000001b3ULL;
  }
  return hash ^ (total_seek << 12);
}

static uint64_t run_bfq(IoSchedBench *restrict s) {
  for (size_t q = 0; q < N_QUEUES; q++) {
    uint32_t w = (uint32_t)((q + 1) * 64);
    uint32_t bud = (uint32_t)(((q & 3U) + 1) * 32);
    s->queues[q] = (BfqQueue){w, bud, 0ULL, ((uint64_t)bud * 65536ULL) / (uint64_t)w, 0, 0, 0};
  }
  for (size_t i = 0; i < N_BIOS; i++) {
    size_t q = s->bios[i].qid;
    size_t t = s->queues[q].tail;
    if (t < Q_CAP) {
      s->q_items[q * Q_CAP + t] = (uint32_t)i;
      s->queues[q].tail = t + 1;
    }
  }
  uint64_t vtime = 0, total_seek = 0, hash = 0x517cc1b727220a95ULL;
  uint32_t head_pos = 0;
  for (size_t iter = 0; iter < N_BIOS; iter++) {
    size_t best_q = N_QUEUES, fb_q = N_QUEUES;
    uint64_t best_vf = 0xffffffffffffffffULL, fb_vf = 0xffffffffffffffffULL;
    for (size_t q = 0; q < N_QUEUES; q++) {
      BfqQueue qu = s->queues[q];
      if (qu.head < qu.tail) {
        if (qu.vfinish < fb_vf) { fb_vf = qu.vfinish; fb_q = q; }
        if (qu.vstart <= vtime && qu.vfinish < best_vf) { best_vf = qu.vfinish; best_q = q; }
      }
    }
    if (best_q == N_QUEUES) best_q = fb_q;
    if (best_q == N_QUEUES) break;
    uint32_t bud_rem = s->queues[best_q].budget;
    uint32_t served = 0;
    while (s->queues[best_q].head < s->queues[best_q].tail) {
      size_t h = s->queues[best_q].head;
      uint32_t bid = s->q_items[best_q * Q_CAP + h];
      BioReq b = s->bios[bid];
      if (served > 0U && (uint32_t)b.sectors > bud_rem) break;
      s->queues[best_q].head = h + 1;
      uint32_t dist = (b.sector >= head_pos) ? (b.sector - head_pos) : (head_pos - b.sector);
      total_seek += (uint64_t)dist;
      head_pos = b.sector + (uint32_t)b.sectors;
      served += (uint32_t)b.sectors;
      bud_rem = (bud_rem > (uint32_t)b.sectors) ? (bud_rem - (uint32_t)b.sectors) : 0U;
      hash = (hash ^ ((uint64_t)bid + ((uint64_t)best_q << 12) + (uint64_t)served)) * 0x100000001b3ULL;
    }
    s->queues[best_q].served_sectors += (uint64_t)served;
    uint64_t dv = ((uint64_t)served * 65536ULL) / (uint64_t)s->queues[best_q].weight;
    vtime += (uint64_t)served * 4096ULL;
    s->queues[best_q].vstart += dv + 1ULL;
    s->queues[best_q].vfinish = s->queues[best_q].vstart +
                                (((uint64_t)s->queues[best_q].budget * 65536ULL) /
                                 (uint64_t)s->queues[best_q].weight);
  }
  uint64_t served_tot = 0;
  for (size_t q = 0; q < N_QUEUES; q++) served_tot += s->queues[q].served_sectors;
  return hash ^ total_seek ^ (served_tot << 20);
}

int main(void) {
  IoSchedBench *bench = (IoSchedBench *)calloc(1, sizeof(IoSchedBench));
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0x7760123456789abcULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    uint64_t s = 0x77600001ULL + (uint64_t)r * 0x9e3779b9ULL;
    gen_bios(bench, s);
    uint64_t h1 = run_clook(bench, (uint32_t)(s & 0x000fffffULL));
    uint64_t h2 = run_bfq(bench);
    checksum = (checksum ^ h1 ^ (h2 * 3ULL)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0389_disk_elevator_bfq checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(bench);
  return 0;
}
