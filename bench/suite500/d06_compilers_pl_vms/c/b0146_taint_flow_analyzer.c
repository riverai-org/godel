#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { NB = 256, NV = 16, PER_BLK = 8 };
enum { T_SOURCE = 0, T_COMBINE = 1, T_SANITIZE = 2, T_BRANCH = 3, T_SINK = 4 };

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

typedef struct { uint8_t op, dst, s0, s1; uint32_t mask; } TaintInst;

typedef struct {
  uint16_t succ0[NB], succ1[NB];
  TaintInst insts[NB * PER_BLK];
  uint32_t t_in[NB * NV], t_out[NB * NV], pc_in[NB], pc_out[NB];
} TaintAnalyzer;

static void ta_build(TaintAnalyzer *restrict t, uint64_t seed0) {
  uint64_t rng = seed0;
  for (size_t b = 0; b < NB; b++) {
    t->succ0[b] = (uint16_t)(b + 1 < NB ? b + 1 : b);
    rng = splitmix64(rng);
    size_t alt;
    if (b > 6 && (rng & 7ULL) == 0ULL) alt = b - 1 - ((size_t)(rng >> 4) & 5U);
    else if (b + 2 < NB) { size_t j = b + 2 + ((size_t)(rng >> 4) & 7U); alt = j < NB ? j : NB - 1; }
    else alt = b;
    t->succ1[b] = (uint16_t)alt;
    for (size_t k = 0; k < PER_BLK; k++) {
      rng = splitmix64(rng);
      uint8_t d = (uint8_t)(rng & 15ULL), s0 = (uint8_t)((rng >> 6) & 15ULL), s1 = (uint8_t)((rng >> 12) & 15ULL);
      uint64_t sel = (rng >> 18) & 15ULL;
      uint8_t op = sel < 2 ? T_SOURCE : (sel < 9 ? T_COMBINE : (sel < 12 ? T_SANITIZE : (sel < 14 ? T_BRANCH : T_SINK)));
      uint32_t lbl = (uint32_t)((rng >> 24) & 15ULL);
      uint32_t mask = op == T_SOURCE ? (1U << lbl)
                    : (op == T_SANITIZE ? ((1U << lbl) | (1U << ((lbl + 1U) & 15U)))
                    : (uint32_t)((rng >> 24) & 0xffffULL));
      t->insts[b * PER_BLK + k] = (TaintInst){op, d, s0, s1, mask};
    }
  }
}

static uint64_t ta_run(TaintAnalyzer *restrict t) {
  memset(t->t_in, 0, sizeof(t->t_in));
  memset(t->t_out, 0, sizeof(t->t_out));
  memset(t->pc_in, 0, sizeof(t->pc_in));
  memset(t->pc_out, 0, sizeof(t->pc_out));

  for (size_t iter = 0; iter < 24; iter++) {
    bool ch = false;
    for (size_t b = 0; b < NB; b++) {
      size_t bv = b * NV;
      memcpy(t->t_out + bv, t->t_in + bv, NV * sizeof(uint32_t));
      uint32_t pc_t = t->pc_in[b];
      for (size_t k = 0; k < PER_BLK; k++) {
        TaintInst ins = t->insts[b * PER_BLK + k];
        if (ins.op == T_SOURCE) t->t_out[bv + ins.dst] = ins.mask | pc_t;
        else if (ins.op == T_COMBINE) t->t_out[bv + ins.dst] = t->t_out[bv + ins.s0] | t->t_out[bv + ins.s1] | pc_t;
        else if (ins.op == T_SANITIZE) t->t_out[bv + ins.dst] = t->t_out[bv + ins.s0] & ~ins.mask;
        else if (ins.op == T_BRANCH) pc_t |= (t->t_out[bv + ins.s0] & 0xffU);
      }
      t->pc_out[b] = pc_t;
      size_t s0 = t->succ0[b], s1 = t->succ1[b];
      for (size_t w = 0; w < 2; w++) {
        size_t dst = w == 0 ? s0 : s1;
        if ((w == 1 && s1 == s0) || dst == b) continue;
        size_t dv = dst * NV;
        for (size_t v = 0; v < NV; v++) {
          uint32_t nt = t->t_in[dv + v] | t->t_out[bv + v];
          if (nt != t->t_in[dv + v]) { t->t_in[dv + v] = nt; ch = true; }
        }
        uint32_t npc = t->pc_in[dst] | (pc_t & 0x0fU);
        if (npc != t->pc_in[dst]) { t->pc_in[dst] = npc; ch = true; }
      }
    }
    if (!ch) break;
  }
  uint64_t violations = 0, sink_h = 0xcbf29ce484222325ULL;
  for (size_t b = 0; b < NB; b++) {
    size_t bv = b * NV;
    uint32_t pc_t = t->pc_out[b];
    for (size_t k = 0; k < PER_BLK; k++) {
      TaintInst ins = t->insts[b * PER_BLK + k];
      if (ins.op == T_SINK) {
        uint32_t leaked = (t->t_out[bv + ins.s0] | pc_t) & ins.mask;
        if (leaked) {
          violations++;
          sink_h = (sink_h ^ (uint64_t)leaked ^ ((uint64_t)b << 16)) * 0x100000001b3ULL;
        }
      }
    }
  }
  uint64_t state_h = 0;
  for (size_t i = 0; i < NB * NV; i++) state_h = (state_h ^ (uint64_t)t->t_out[i]) * 0x100000001b3ULL;
  return sink_h ^ state_h ^ (violations * 0x9e3779b97f4a7c15ULL);
}

int main(void) {
  TaintAnalyzer *ta = (TaintAnalyzer *)calloc(1, sizeof(TaintAnalyzer));
  ta_build(ta, 0x2977a10700000297ULL);
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0x517cc1b727220a95ULL;
  for (size_t round = 0; round < 160; round++) {
    if ((round & 15) == 0) ta_build(ta, 0x2977a10700000297ULL + (uint64_t)round * 0x9e3779b97f4a7c15ULL);
    checksum = (checksum ^ ta_run(ta)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0146_taint_flow_analyzer checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(ta);
  return 0;
}
