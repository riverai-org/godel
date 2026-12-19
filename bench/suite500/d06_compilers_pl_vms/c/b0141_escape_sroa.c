#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N_OBJS = 512, N_INSTS = 4096, FIELDS = 4 };
enum { ESC_NONE = 0, ESC_ARG = 1, ESC_GLOBAL = 2 };
enum { OP_ALLOC = 0, OP_STORE_F = 1, OP_LOAD_F = 2, OP_STORE_PTR = 3, OP_CALL_ARG = 4, OP_RET_GLOBAL = 5 };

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

typedef struct { uint8_t op; uint16_t a, b; uint64_t imm; } SroaInst;

typedef struct {
  SroaInst insts[N_INSTS];
  uint8_t esc[N_OBJS];
  uint16_t cg_from[N_INSTS], cg_to[N_INSTS];
  size_t n_cg;
  uint64_t scalars[N_OBJS * FIELDS];
} EscapeSroa;

static void es_build(EscapeSroa *restrict s, uint64_t seed0) {
  uint64_t rng = seed0;
  for (size_t i = 0; i < N_OBJS; i++) s->insts[i] = (SroaInst){OP_ALLOC, (uint16_t)i, 0, 0};
  for (size_t i = N_OBJS; i < N_INSTS; i++) {
    rng = splitmix64(rng);
    uint16_t obj = (uint16_t)(rng & 511ULL);
    uint64_t sel = (rng >> 10) & 31ULL;
    if (sel < 12) s->insts[i] = (SroaInst){OP_STORE_F, obj, (uint16_t)((rng >> 16) & 3ULL), rng};
    else if (sel < 24) s->insts[i] = (SroaInst){OP_LOAD_F, obj, (uint16_t)((rng >> 16) & 3ULL), 0};
    else if (sel < 29) s->insts[i] = (SroaInst){OP_STORE_PTR, obj, (uint16_t)((rng >> 16) & 511ULL), 0};
    else if (sel == 29) s->insts[i] = (SroaInst){OP_CALL_ARG, obj, 0, 0};
    else s->insts[i] = (SroaInst){OP_RET_GLOBAL, obj, 0, 0};
  }
}

static uint64_t es_run(EscapeSroa *restrict s) {
  memset(s->esc, ESC_NONE, sizeof(s->esc));
  s->n_cg = 0;
  for (size_t i = 0; i < N_INSTS; i++) {
    SroaInst ins = s->insts[i];
    if (ins.op == OP_STORE_PTR) { s->cg_from[s->n_cg] = ins.a; s->cg_to[s->n_cg++] = ins.b; }
    else if (ins.op == OP_CALL_ARG) { if (s->esc[ins.a] < ESC_ARG) s->esc[ins.a] = ESC_ARG; }
    else if (ins.op == OP_RET_GLOBAL) s->esc[ins.a] = ESC_GLOBAL;
  }
  for (size_t iter = 0; iter < 24; iter++) {
    bool ch = false;
    for (size_t e = 0; e < s->n_cg; e++) {
      uint8_t he = s->esc[s->cg_from[e]];
      uint16_t child = s->cg_to[e];
      if (he > s->esc[child]) { s->esc[child] = he; ch = true; }
    }
    if (!ch) break;
  }
  memset(s->scalars, 0, sizeof(s->scalars));
  uint64_t pl = 0, ps = 0, fv = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < N_INSTS; i++) {
    SroaInst ins = s->insts[i];
    if (s->esc[ins.a] == ESC_NONE) {
      size_t slot = (size_t)ins.a * FIELDS + ins.b;
      if (ins.op == OP_STORE_F) { s->scalars[slot] = ins.imm; ps++; }
      else if (ins.op == OP_LOAD_F) { fv = (fv ^ s->scalars[slot]) * 0x100000001b3ULL; pl++; }
    }
  }
  uint64_t n_sroa = 0, n_glob = 0;
  for (size_t i = 0; i < N_OBJS; i++) {
    if (s->esc[i] == ESC_NONE) n_sroa++;
    else if (s->esc[i] == ESC_GLOBAL) n_glob++;
  }
  return fv ^ (n_sroa * 0x9e3779b97f4a7c15ULL) ^ (n_glob << 20) ^ (pl * 31ULL) ^ ps;
}

int main(void) {
  EscapeSroa *pass = (EscapeSroa *)calloc(1, sizeof(EscapeSroa));
  es_build(pass, 0x292e5ca000000292ULL);
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0x517cc1b727220a95ULL;
  for (size_t round = 0; round < 800; round++) {
    if ((round & 15) == 0) {
      es_build(pass, 0x292e5ca000000292ULL + (uint64_t)round * 0x9e3779b97f4a7c15ULL);
    }
    checksum = (checksum ^ es_run(pass)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0141_escape_sroa checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(pass);
  return 0;
}
