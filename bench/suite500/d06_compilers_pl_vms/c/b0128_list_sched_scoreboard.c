#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { NI = 512, MAX_EDGES = 2048, MAX_CYCLES = 4096 };
enum { UNIT_ALU = 0, UNIT_MUL = 1, UNIT_MEM = 2 };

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

typedef struct { uint16_t to; uint8_t lat; } DagEdge;

typedef struct {
  uint8_t unit[NI];
  uint32_t succ_off[NI + 1];
  DagEdge succ_edge[MAX_EDGES];
  uint16_t indeg[NI], rem_pred[NI], ready[NI];
  uint32_t height[NI], earliest[NI], sched_cyc[NI];
  uint8_t sb_alu[MAX_CYCLES], sb_mul[MAX_CYCLES], sb_mem[MAX_CYCLES];
} ListSched;

static void ls_build(ListSched *restrict s, uint64_t seed0) {
  uint64_t rng = seed0;
  memset(s->indeg, 0, sizeof(s->indeg));
  for (size_t i = 0; i < NI; i++) {
    rng = splitmix64(rng);
    uint8_t r = (uint8_t)(rng & 7ULL);
    s->unit[i] = r < 4 ? UNIT_ALU : (r < 6 ? UNIT_MUL : UNIT_MEM);
  }
  size_t ecnt = 0;
  for (size_t u = 0; u < NI; u++) {
    s->succ_off[u] = (uint32_t)ecnt;
    uint8_t u_lat = s->unit[u] == UNIT_ALU ? 1 : (s->unit[u] == UNIT_MUL ? 3 : 4);
    rng = splitmix64(rng);
    size_t deg = 1 + (size_t)(rng & 3ULL);
    for (size_t k = 0; k < deg; k++) {
      if (u + 1 < NI && ecnt < MAX_EDGES) {
        rng = splitmix64(rng);
        size_t span = (NI - 1 - u < 24) ? (NI - 1 - u) : 24;
        size_t v = u + 1 + ((size_t)rng % span);
        s->succ_edge[ecnt++] = (DagEdge){(uint16_t)v, u_lat};
        s->indeg[v]++;
      }
    }
  }
  s->succ_off[NI] = (uint32_t)ecnt;
}

static uint64_t ls_schedule(ListSched *restrict s) {
  for (size_t u = NI; u-- > 0;) {
    uint32_t h = s->unit[u] == UNIT_ALU ? 1 : (s->unit[u] == UNIT_MUL ? 3 : 4);
    for (uint32_t k = s->succ_off[u]; k < s->succ_off[u + 1]; k++) {
      uint32_t c = (uint32_t)s->succ_edge[k].lat + s->height[s->succ_edge[k].to];
      if (c > h) h = c;
    }
    s->height[u] = h;
    s->rem_pred[u] = s->indeg[u];
    s->earliest[u] = 0;
    s->sched_cyc[u] = 0;
  }
  memset(s->sb_alu, 0, sizeof(s->sb_alu));
  memset(s->sb_mul, 0, sizeof(s->sb_mul));
  memset(s->sb_mem, 0, sizeof(s->sb_mem));
  size_t rlen = 0;
  for (size_t i = 0; i < NI; i++) if (s->rem_pred[i] == 0) s->ready[rlen++] = (uint16_t)i;
  uint32_t max_cyc = 0;
  for (size_t issued = 0; issued < NI && rlen > 0; issued++) {
    size_t bp = 0, bu = s->ready[0];
    uint32_t be = s->earliest[bu], bh = s->height[bu];
    for (size_t p = 1; p < rlen; p++) {
      size_t cand = s->ready[p];
      uint32_t ce = s->earliest[cand], ch = s->height[cand];
      if (ce < be || (ce == be && ch > bh)) { bp = p; bu = cand; be = ce; bh = ch; }
    }
    s->ready[bp] = s->ready[--rlen];
    size_t cyc = be;
    uint8_t un = s->unit[bu];
    while (cyc < MAX_CYCLES - 1) {
      bool ok = un == UNIT_ALU ? (s->sb_alu[cyc] < 2) : (un == UNIT_MUL ? (s->sb_mul[cyc] < 1) : (s->sb_mem[cyc] < 1));
      if (ok) break;
      cyc++;
    }
    if (un == UNIT_ALU) s->sb_alu[cyc]++;
    else if (un == UNIT_MUL) s->sb_mul[cyc]++;
    else s->sb_mem[cyc]++;
    s->sched_cyc[bu] = (uint32_t)cyc;
    if ((uint32_t)cyc > max_cyc) max_cyc = (uint32_t)cyc;
    for (uint32_t k = s->succ_off[bu]; k < s->succ_off[bu + 1]; k++) {
      size_t v = s->succ_edge[k].to;
      uint32_t ra = (uint32_t)cyc + (uint32_t)s->succ_edge[k].lat;
      if (ra > s->earliest[v]) s->earliest[v] = ra;
      if (--s->rem_pred[v] == 0) s->ready[rlen++] = (uint16_t)v;
    }
  }
  uint64_t h = (uint64_t)max_cyc * 0x9e3779b97f4a7c15ULL;
  for (size_t i = 0; i < NI; i++) {
    h = (h ^ ((uint64_t)s->sched_cyc[i] * 31ULL) ^ (uint64_t)s->height[i]) * 0x100000001b3ULL;
  }
  return h;
}

int main(void) {
  ListSched *ls = (ListSched *)calloc(1, sizeof(ListSched));
  ls_build(ls, 0x2715c4ed00000271ULL);
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t round = 0; round < 480; round++) {
    if ((round & 15) == 0) {
      ls_build(ls, 0x2715c4ed00000271ULL + (uint64_t)round * 0x517cc1b727220a95ULL);
    }
    checksum = (checksum ^ ls_schedule(ls)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0128_list_sched_scoreboard checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(ls);
  return 0;
}
