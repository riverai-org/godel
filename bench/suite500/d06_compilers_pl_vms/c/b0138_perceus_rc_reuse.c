#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N_BLK = 256, PER_BLK = 16, NI = 4096, N_VARS = 64 };
enum { OP_ALLOC = 0, OP_PROJ = 1, OP_USE = 2, OP_RET = 3 };
enum { P_DUP = 10, P_DROP = 11, P_DROP_REUSE = 12, P_ALLOC_REUSE = 13, P_ALLOC_FRESH = 14 };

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

typedef struct { uint8_t op, dst, s0, s1, arity; } IrOp;
typedef struct { uint8_t kind, var_id, tok_var, arity; } RcOp;

typedef struct {
  IrOp ir[NI];
  uint8_t var_arity[N_VARS];
  RcOp out[NI * 4];
  size_t out_len;
  uint64_t dups, drops, reuses;
} PerceusPass;

static void pc_build(PerceusPass *restrict p, uint64_t seed0) {
  uint64_t rng = seed0;
  for (size_t b = 0; b < N_BLK; b++) {
    size_t base = b * PER_BLK;
    for (size_t k = 0; k < PER_BLK; k++) {
      rng = splitmix64(rng);
      uint8_t d = (uint8_t)((k + (size_t)(rng & 31ULL)) & 63U);
      uint8_t s0 = (uint8_t)((rng >> 8) & 63ULL);
      uint8_t s1 = (uint8_t)((rng >> 16) & 63ULL);
      uint8_t ar = (uint8_t)(1U + ((rng >> 24) & 3ULL));
      uint8_t op = (k + 1 == PER_BLK) ? OP_RET : (((rng & 3ULL) == 0) ? OP_ALLOC : (((rng & 3ULL) == 1) ? OP_PROJ : OP_USE));
      p->ir[base + k] = (IrOp){op, d, s0, s1, ar};
    }
  }
}

static inline void pc_emit(PerceusPass *restrict p, uint8_t kind, uint8_t v, uint8_t tok, uint8_t ar) {
  if (p->out_len < NI * 4) p->out[p->out_len++] = (RcOp){kind, v, tok, ar};
}

static void pc_lower_block(PerceusPass *restrict p, size_t base) {
  memset(p->var_arity, 0, sizeof(p->var_arity));
  for (size_t k = 0; k < PER_BLK; k++) {
    IrOp ins = p->ir[base + k];
    if (ins.op == OP_ALLOC) p->var_arity[ins.dst] = ins.arity;
  }
  uint64_t live_after[PER_BLK];
  uint64_t live = 0;
  for (size_t k = PER_BLK; k-- > 0;) {
    live_after[k] = live;
    IrOp ins = p->ir[base + k];
    if (ins.op == OP_RET) live |= (1ULL << ins.s0);
    else {
      live &= ~(1ULL << ins.dst);
      live |= (1ULL << ins.s0);
      if (ins.op != OP_PROJ) live |= (1ULL << ins.s1);
    }
  }
  uint8_t tok_var[5] = {255, 255, 255, 255, 255};
  for (size_t idx = 0; idx < PER_BLK; idx++) {
    IrOp ins = p->ir[base + idx];
    uint64_t la = live_after[idx];
    if (ins.op == OP_RET) {
      if (la & (1ULL << ins.s0)) { pc_emit(p, P_DUP, ins.s0, 0, 0); p->dups++; }
      continue;
    }
    bool s0_la = (la & (1ULL << ins.s0)) != 0 || (ins.op != OP_PROJ && ins.s0 == ins.s1);
    if (s0_la) { pc_emit(p, P_DUP, ins.s0, 0, 0); p->dups++; }
    else {
      uint8_t ar0 = p->var_arity[ins.s0];
      if (ar0 >= 1 && ar0 <= 4 && tok_var[ar0] == 255) { tok_var[ar0] = ins.s0; pc_emit(p, P_DROP_REUSE, ins.s0, ins.s0, ar0); }
      else { pc_emit(p, P_DROP, ins.s0, 0, ar0); p->drops++; }
    }
    if (ins.op != OP_PROJ) {
      if (la & (1ULL << ins.s1)) { pc_emit(p, P_DUP, ins.s1, 0, 0); p->dups++; }
      else {
        uint8_t ar1 = p->var_arity[ins.s1];
        if (ar1 >= 1 && ar1 <= 4 && tok_var[ar1] == 255) { tok_var[ar1] = ins.s1; pc_emit(p, P_DROP_REUSE, ins.s1, ins.s1, ar1); }
        else { pc_emit(p, P_DROP, ins.s1, 0, ar1); p->drops++; }
      }
    }
    if (ins.op == OP_ALLOC) {
      if (tok_var[ins.arity] != 255) { pc_emit(p, P_ALLOC_REUSE, ins.dst, tok_var[ins.arity], ins.arity); tok_var[ins.arity] = 255; p->reuses++; }
      else pc_emit(p, P_ALLOC_FRESH, ins.dst, 0, ins.arity);
    }
  }
  for (size_t ar = 1; ar < 5; ar++) {
    if (tok_var[ar] != 255) { pc_emit(p, P_DROP, tok_var[ar], 0, (uint8_t)ar); p->drops++; }
  }
}

static uint64_t pc_run(PerceusPass *restrict p) {
  p->out_len = 0; p->dups = 0; p->drops = 0; p->reuses = 0;
  for (size_t b = 0; b < N_BLK; b++) pc_lower_block(p, b * PER_BLK);
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < p->out_len; i++) {
    RcOp op = p->out[i];
    uint64_t packed = ((uint64_t)op.kind << 24) | ((uint64_t)op.var_id << 16) | ((uint64_t)op.tok_var << 8) | (uint64_t)op.arity;
    h = (h ^ packed) * 0x100000001b3ULL;
  }
  return h ^ (p->dups * 31ULL) ^ (p->drops << 12) ^ (p->reuses * 0x9e3779b97f4a7c15ULL);
}

int main(void) {
  PerceusPass *pass = (PerceusPass *)calloc(1, sizeof(PerceusPass));
  pc_build(pass, 0x2870e4ce00000287ULL);
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0x517cc1b727220a95ULL;
  for (size_t round = 0; round < 240; round++) {
    if ((round & 15) == 0) {
      pc_build(pass, 0x2870e4ce00000287ULL + (uint64_t)round * 0x9e3779b97f4a7c15ULL);
    }
    checksum = (checksum ^ pc_run(pass)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0138_perceus_rc_reuse checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(pass);
  return 0;
}
