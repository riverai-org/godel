#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { NB = 256, PER_BLK = 12, NI = 3072 };
static const uint32_t NONE32 = 0xffffffffU;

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

typedef struct { uint16_t dst, s0, s1; uint8_t pure, hoisted; } LoopInst;

typedef struct {
  uint16_t succ0[NB], succ1[NB], pred_to[NB * 4], def_blk[NI], wl[NB];
  uint32_t pred_off[NB + 1], idom[NB];
  LoopInst insts[NI];
  uint8_t in_loop[NB], is_inv[NI];
} LicmPass;

static void licm_build(LicmPass *restrict l, uint64_t seed0) {
  uint64_t rng = seed0;
  uint32_t pdeg[NB];
  memset(pdeg, 0, sizeof(pdeg));
  for (size_t b = 0; b < NB; b++) {
    size_t s0 = b + 1 < NB ? b + 1 : b;
    l->succ0[b] = (uint16_t)s0;
    if (s0 != b) pdeg[s0]++;
    rng = splitmix64(rng);
    size_t alt;
    if ((b & 15U) == 12U && b >= 8) alt = b - 8;
    else if ((b & 31U) == 28U && b >= 24) alt = b - 24;
    else if (b + 3 < NB && (rng & 3ULL) == 0ULL) alt = b + 2 + ((size_t)(rng >> 4) & 1U);
    else alt = s0;
    l->succ1[b] = (uint16_t)alt;
    if (alt != b && alt != s0) pdeg[alt]++;
  }
  uint32_t sum = 0;
  for (size_t b = 0; b < NB; b++) { l->pred_off[b] = sum; sum += pdeg[b]; pdeg[b] = l->pred_off[b]; }
  l->pred_off[NB] = sum;
  for (size_t b = 0; b < NB; b++) {
    size_t s0 = l->succ0[b], s1 = l->succ1[b];
    if (s0 != b) l->pred_to[pdeg[s0]++] = (uint16_t)b;
    if (s1 != b && s1 != s0) l->pred_to[pdeg[s1]++] = (uint16_t)b;
  }
  for (size_t b = 0; b < NB; b++) {
    size_t base = b * PER_BLK;
    for (size_t k = 0; k < PER_BLK; k++) {
      rng = splitmix64(rng);
      size_t id = base + k;
      uint16_t s0;
      if (id == 0) s0 = 0;
      else if ((rng & 3ULL) != 0ULL && base >= PER_BLK) {
        size_t span = base < 128 ? base : 128;
        s0 = (uint16_t)(base - 1 - ((size_t)(rng >> 4) % span));
      } else s0 = (uint16_t)((size_t)(rng >> 4) % id);
      uint16_t s1 = id == 0 ? 0 : (uint16_t)((size_t)(rng >> 16) % id);
      l->insts[id] = (LoopInst){(uint16_t)id, s0, s1, (uint8_t)((rng & 7ULL) == 0ULL ? 0 : 1), 0};
      l->def_blk[id] = (uint16_t)b;
    }
  }
}

static inline bool doms(const LicmPass *restrict l, uint32_t a, uint32_t cur) {
  for (size_t s = 0; s < NB; s++) {
    if (cur == a) return true;
    if (cur == 0 || cur == NONE32) return false;
    cur = l->idom[cur];
  }
  return false;
}

static inline uint32_t isect(const LicmPass *restrict l, uint32_t a, uint32_t b) {
  while (a != b) { if (a > b) a = l->idom[a]; else b = l->idom[b]; }
  return a;
}

static uint64_t hoist_loop(LicmPass *restrict l, size_t header, size_t latch) {
  memset(l->in_loop, 0, sizeof(l->in_loop));
  l->in_loop[header] = 1;
  size_t sp = 0;
  if (!l->in_loop[latch]) { l->in_loop[latch] = 1; l->wl[sp++] = (uint16_t)latch; }
  while (sp > 0) {
    size_t u = l->wl[--sp];
    for (uint32_t k = l->pred_off[u]; k < l->pred_off[u + 1]; k++) {
      size_t p = l->pred_to[k];
      if (!l->in_loop[p]) { l->in_loop[p] = 1; l->wl[sp++] = (uint16_t)p; }
    }
  }
  for (size_t i = 0; i < NI; i++) l->is_inv[i] = l->in_loop[l->def_blk[i]] ? 0 : 1;
  uint64_t hoisted = 0;
  for (size_t iter = 0; iter < 8; iter++) {
    bool ch = false;
    for (size_t b = 0; b < NB; b++) {
      if (!l->in_loop[b]) continue;
      size_t base = b * PER_BLK;
      for (size_t k = 0; k < PER_BLK; k++) {
        size_t id = base + k;
        LoopInst ins = l->insts[id];
        if (!l->is_inv[id] && ins.pure && l->is_inv[ins.s0] && l->is_inv[ins.s1]) {
          l->is_inv[id] = 1; l->insts[id].hoisted = 1; hoisted++; ch = true;
        }
      }
    }
    if (!ch) break;
  }
  return hoisted;
}

static uint64_t licm_run(LicmPass *restrict l) {
  for (size_t i = 0; i < NI; i++) l->insts[i].hoisted = 0;
  for (size_t i = 0; i < NB; i++) l->idom[i] = NONE32;
  l->idom[0] = 0;
  for (size_t iter = 0; iter < 24; iter++) {
    bool ch = false;
    for (size_t b = 1; b < NB; b++) {
      uint32_t ni = NONE32;
      for (uint32_t k = l->pred_off[b]; k < l->pred_off[b + 1]; k++) {
        uint32_t p = l->pred_to[k];
        if (l->idom[p] != NONE32) ni = (ni == NONE32) ? p : isect(l, p, ni);
      }
      if (ni != NONE32 && l->idom[b] != ni) { l->idom[b] = ni; ch = true; }
    }
    if (!ch) break;
  }
  uint64_t n_loops = 0, total_hoisted = 0;
  for (size_t u = 0; u < NB; u++) {
    size_t s0 = l->succ0[u], s1 = l->succ1[u];
    if (s0 != u && doms(l, (uint32_t)s0, (uint32_t)u)) { n_loops++; total_hoisted += hoist_loop(l, s0, u); }
    if (s1 != u && s1 != s0 && doms(l, (uint32_t)s1, (uint32_t)u)) { n_loops++; total_hoisted += hoist_loop(l, s1, u); }
  }
  uint64_t hc = 0;
  for (size_t i = 0; i < NI; i++) if (l->insts[i].hoisted) hc++;
  return (n_loops * 0x9e3779b97f4a7c15ULL) ^ (total_hoisted * 31ULL) ^ (hc << 16);
}

int main(void) {
  LicmPass *licm = (LicmPass *)calloc(1, sizeof(LicmPass));
  licm_build(licm, 0x29311c3000000293ULL);
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t round = 0; round < 240; round++) {
    if ((round & 15) == 0) {
      licm_build(licm, 0x29311c3000000293ULL + (uint64_t)round * 0x517cc1b727220a95ULL);
    }
    checksum = (checksum ^ licm_run(licm)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0142_loop_licm_hoist checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(licm);
  return 0;
}
