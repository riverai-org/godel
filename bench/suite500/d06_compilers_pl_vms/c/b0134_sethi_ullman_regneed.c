#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { NODES = 4096, K_REGS = 6 };
enum { OP_LEAF = 0, OP_ADD = 1, OP_SUB = 2, OP_MUL = 3, OP_XOR = 4 };
static const uint16_t NONE16 = 0xffffU;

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

typedef struct { uint8_t op, ershov; uint16_t lhs, rhs; uint32_t val; } ExprNode;

typedef struct {
  ExprNode nodes[NODES];
  size_t n_nodes;
  uint64_t emit_hash, spills, insns;
} SethiUllman;

static uint16_t su_build(SethiUllman *restrict s, size_t depth, uint64_t *restrict rngp) {
  uint64_t rng = splitmix64(*rngp);
  *rngp = rng;
  if (depth == 0 || s->n_nodes + 3 >= NODES || (depth < 6 && (rng & 7ULL) == 0ULL)) {
    size_t id = s->n_nodes++;
    s->nodes[id] = (ExprNode){OP_LEAF, 0, NONE16, NONE16, (uint32_t)(rng & 1023ULL)};
    return (uint16_t)id;
  }
  uint8_t op = (uint8_t)(1U + (rng & 3ULL));
  size_t ld = ((rng & 16ULL) != 0ULL && depth > 1) ? depth - 2 : depth - 1;
  size_t rd = ((rng & 32ULL) != 0ULL && depth > 1) ? depth - 2 : depth - 1;
  uint16_t l = su_build(s, ld, rngp);
  uint16_t r = su_build(s, rd, rngp);
  size_t id = s->n_nodes++;
  s->nodes[id] = (ExprNode){op, 0, l, r, 0};
  return (uint16_t)id;
}

static uint8_t su_label(SethiUllman *restrict s, size_t id, bool is_left) {
  ExprNode nd = s->nodes[id];
  if (nd.op == OP_LEAF) {
    uint8_t lbl = is_left ? 1 : 0;
    s->nodes[id].ershov = lbl;
    return lbl;
  }
  uint8_t ll = su_label(s, nd.lhs, true);
  uint8_t rl = su_label(s, nd.rhs, false);
  uint8_t lbl = (ll == rl) ? (uint8_t)(ll + 1) : (ll > rl ? ll : rl);
  s->nodes[id].ershov = lbl;
  return lbl;
}

static inline void su_emit(SethiUllman *restrict s, uint8_t code, uint8_t r0, uint8_t r1) {
  uint64_t packed = ((uint64_t)code << 16) | ((uint64_t)r0 << 8) | (uint64_t)r1;
  s->emit_hash = (s->emit_hash ^ packed) * 0x100000001b3ULL;
  s->insns++;
}

static void su_gencode(SethiUllman *restrict s, size_t id, uint8_t base_reg, uint8_t avail) {
  ExprNode nd = s->nodes[id];
  if (nd.op == OP_LEAF) { su_emit(s, 10, base_reg, (uint8_t)(nd.val & 255U)); return; }
  size_t l = nd.lhs, r = nd.rhs;
  uint8_t ll = s->nodes[l].ershov, rl = s->nodes[r].ershov;
  if (rl == 0) {
    su_gencode(s, l, base_reg, avail);
    su_emit(s, (uint8_t)(nd.op + 20), base_reg, (uint8_t)(s->nodes[r].val & 255U));
  } else if (ll >= avail && rl >= avail) {
    su_gencode(s, r, base_reg, avail);
    su_emit(s, 30, base_reg, 0);
    s->spills++;
    su_gencode(s, l, base_reg, avail);
    su_emit(s, (uint8_t)(nd.op + 40), base_reg, 0);
  } else if (ll >= rl) {
    su_gencode(s, l, base_reg, avail);
    su_gencode(s, r, (uint8_t)(base_reg + 1), (uint8_t)(avail - 1));
    su_emit(s, nd.op, base_reg, (uint8_t)(base_reg + 1));
  } else {
    su_gencode(s, r, base_reg, avail);
    su_gencode(s, l, (uint8_t)(base_reg + 1), (uint8_t)(avail - 1));
    su_emit(s, (uint8_t)(nd.op + 10), base_reg, (uint8_t)(base_reg + 1));
  }
}

static uint64_t su_run(SethiUllman *restrict s, uint64_t seed0) {
  s->n_nodes = 0;
  s->emit_hash = 0xcbf29ce484222325ULL;
  s->spills = 0; s->insns = 0;
  uint64_t rng = seed0;
  size_t root = su_build(s, 11, &rng);
  uint8_t need = su_label(s, root, true);
  su_gencode(s, root, 0, K_REGS);
  uint64_t max_e = 0;
  for (size_t i = 0; i < s->n_nodes; i++) if (s->nodes[i].ershov > max_e) max_e = s->nodes[i].ershov;
  return s->emit_hash ^ (s->spills * 0x9e3779b97f4a7c15ULL) ^ (s->insns * 31ULL) ^ ((uint64_t)need << 8) ^ max_e;
}

int main(void) {
  SethiUllman *su = (SethiUllman *)calloc(1, sizeof(SethiUllman));
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0x517cc1b727220a95ULL;
  for (size_t round = 0; round < 3200; round++) {
    uint64_t seed = 0x2825e74000000282ULL + (uint64_t)round * 0x9e3779b97f4a7c15ULL;
    checksum = (checksum ^ su_run(su, seed)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0134_sethi_ullman_regneed checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(su);
  return 0;
}
