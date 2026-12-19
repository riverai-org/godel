#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { MAX_DIRECT = 1024, MAX_CPS = 8192, MAX_VARS = 8192 };
enum { D_INT = 0, D_VAR = 1, D_ADD = 2, D_MUL = 3, D_LET = 4 };
enum { C_HALT = 0, C_LETVAL = 1, C_LETPRIM = 2, C_LETCONT = 3, C_JUMP = 4 };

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

typedef struct { uint8_t tag; uint16_t a, b, c; } DirectNode;
typedef struct { uint8_t tag, op; uint16_t a, b, c, next; uint64_t imm; } CpsNode;

typedef struct {
  DirectNode direct[MAX_DIRECT];
  size_t n_direct, n_cps;
  CpsNode cps[MAX_CPS];
  uint16_t next_var, use_cnt[MAX_VARS], subst[MAX_VARS];
  uint8_t const_known[MAX_VARS];
  uint64_t const_val[MAX_VARS], contractions;
} CpsShrink;

static uint16_t cs_build(CpsShrink *restrict s, size_t depth, uint64_t *restrict rngp) {
  uint64_t rng = splitmix64(*rngp);
  *rngp = rng;
  if (depth == 0 || s->n_direct + 4 >= MAX_DIRECT) {
    size_t id = s->n_direct++;
    s->direct[id] = (DirectNode){D_INT, (uint16_t)(rng & 63ULL), 0, 0};
    return (uint16_t)id;
  }
  uint64_t sel = rng & 7ULL;
  if (sel < 2) {
    size_t id = s->n_direct++;
    s->direct[id] = (DirectNode){D_INT, (uint16_t)((rng >> 4) & 63ULL), 0, 0};
    return (uint16_t)id;
  }
  if (sel < 4) {
    uint16_t l = cs_build(s, depth - 1, rngp);
    uint16_t r = cs_build(s, depth - 1, rngp);
    size_t id = s->n_direct++;
    s->direct[id] = (DirectNode){sel == 2 ? D_ADD : D_MUL, l, r, 0};
    return (uint16_t)id;
  }
  uint16_t v = (uint16_t)(1U + ((rng >> 4) & 7ULL));
  uint16_t rhs = cs_build(s, depth - 1, rngp);
  uint16_t body = cs_build(s, depth - 1, rngp);
  size_t id = s->n_direct++;
  s->direct[id] = (DirectNode){D_LET, v, rhs, body};
  return (uint16_t)id;
}

static inline uint16_t cs_mk(CpsShrink *restrict s, CpsNode nd) {
  if (s->n_cps >= MAX_CPS) return 0;
  uint16_t id = (uint16_t)s->n_cps++;
  s->cps[id] = nd;
  return id;
}

static uint16_t cs_to_cps(CpsShrink *restrict s, size_t d_id, uint16_t k_var, size_t depth) {
  if (depth == 0) return cs_mk(s, (CpsNode){C_JUMP, 0, k_var, 0, 0, 0, 0});
  DirectNode dn = s->direct[d_id];
  if (dn.tag == D_INT) {
    uint16_t v = s->next_var++;
    uint16_t jmp = cs_mk(s, (CpsNode){C_JUMP, 0, k_var, v, 0, 0, 0});
    return cs_mk(s, (CpsNode){C_LETVAL, 0, v, 0, 0, jmp, (uint64_t)dn.a});
  }
  if (dn.tag == D_VAR) return cs_mk(s, (CpsNode){C_JUMP, 0, k_var, dn.a, 0, 0, 0});
  if (dn.tag == D_ADD || dn.tag == D_MUL) {
    uint16_t k1 = s->next_var++, va = s->next_var++, k2 = s->next_var++, vb = s->next_var++, r = s->next_var++;
    uint16_t jo = cs_mk(s, (CpsNode){C_JUMP, 0, k_var, r, 0, 0, 0});
    uint16_t pr = cs_mk(s, (CpsNode){C_LETPRIM, dn.tag, r, va, vb, jo, 0});
    uint16_t cr = cs_to_cps(s, dn.b, k2, depth - 1);
    uint16_t lk2 = cs_mk(s, (CpsNode){C_LETCONT, 0, k2, vb, pr, cr, 0});
    uint16_t cl = cs_to_cps(s, dn.a, k1, depth - 1);
    return cs_mk(s, (CpsNode){C_LETCONT, 0, k1, va, lk2, cl, 0});
  }
  uint16_t kl = s->next_var++;
  uint16_t cb = cs_to_cps(s, dn.c, k_var, depth - 1);
  uint16_t cr = cs_to_cps(s, dn.b, kl, depth - 1);
  return cs_mk(s, (CpsNode){C_LETCONT, 0, kl, dn.a, cb, cr, 0});
}

static inline uint16_t cs_res(const CpsShrink *restrict s, uint16_t v) {
  for (size_t step = 0; step < 16; step++) { if (s->subst[v] == v) return v; v = s->subst[v]; }
  return v;
}

static void cs_count(CpsShrink *restrict s, size_t cid, size_t depth) {
  if (depth == 0) return;
  CpsNode nd = s->cps[cid];
  if (nd.tag == C_HALT) s->use_cnt[cs_res(s, nd.a)]++;
  else if (nd.tag == C_JUMP) { s->use_cnt[cs_res(s, nd.a)]++; s->use_cnt[cs_res(s, nd.b)]++; }
  else if (nd.tag == C_LETVAL) cs_count(s, nd.next, depth - 1);
  else if (nd.tag == C_LETPRIM) { s->use_cnt[cs_res(s, nd.b)]++; s->use_cnt[cs_res(s, nd.c)]++; cs_count(s, nd.next, depth - 1); }
  else if (nd.tag == C_LETCONT) { cs_count(s, nd.c, depth - 1); cs_count(s, nd.next, depth - 1); }
}

static size_t cs_shrink(CpsShrink *restrict s, size_t cid, size_t depth) {
  if (depth == 0) return cid;
  CpsNode nd = s->cps[cid];
  if (nd.tag == C_LETVAL) {
    s->const_known[nd.a] = 1; s->const_val[nd.a] = nd.imm;
    if (s->use_cnt[nd.a] == 0) { s->contractions++; return cs_shrink(s, nd.next, depth - 1); }
    s->cps[cid].next = (uint16_t)cs_shrink(s, nd.next, depth - 1);
    return cid;
  }
  if (nd.tag == C_LETPRIM) {
    uint16_t vb = cs_res(s, nd.b), vc = cs_res(s, nd.c);
    s->cps[cid].b = vb; s->cps[cid].c = vc;
    if (s->use_cnt[nd.a] == 0) { s->contractions++; return cs_shrink(s, nd.next, depth - 1); }
    if (s->const_known[vb] && s->const_known[vc]) {
      uint64_t f = nd.op == D_ADD ? (s->const_val[vb] + s->const_val[vc]) : (s->const_val[vb] * s->const_val[vc]);
      s->cps[cid].tag = C_LETVAL; s->cps[cid].imm = f;
      s->const_known[nd.a] = 1; s->const_val[nd.a] = f; s->contractions++;
    }
    s->cps[cid].next = (uint16_t)cs_shrink(s, nd.next, depth - 1);
    return cid;
  }
  if (nd.tag == C_LETCONT) {
    size_t ns = cs_shrink(s, nd.next, depth - 1);
    size_t bs = cs_shrink(s, nd.c, depth - 1);
    CpsNode nn = s->cps[ns];
    if (nn.tag == C_JUMP && cs_res(s, nn.a) == nd.a && s->use_cnt[nd.a] == 1) {
      s->subst[nd.b] = cs_res(s, nn.b);
      s->contractions++;
      return cs_shrink(s, bs, depth - 1);
    }
    s->cps[cid].c = (uint16_t)bs; s->cps[cid].next = (uint16_t)ns;
    return cid;
  }
  return cid;
}

static uint64_t cs_run(CpsShrink *restrict s, uint64_t seed0) {
  s->n_direct = 0; s->n_cps = 0; s->next_var = 16; s->contractions = 0;
  uint64_t rng = seed0;
  uint16_t droot = cs_build(s, 8, &rng);
  uint16_t kh = s->next_var++, ph = s->next_var++;
  uint16_t hb = cs_mk(s, (CpsNode){C_HALT, 0, ph, 0, 0, 0, 0});
  uint16_t bc = cs_to_cps(s, droot, kh, 16);
  size_t root = cs_mk(s, (CpsNode){C_LETCONT, 0, kh, ph, hb, bc, 0});
  size_t nv = s->next_var;
  for (size_t i = 0; i < nv; i++) { s->subst[i] = (uint16_t)i; s->const_known[i] = 0; s->const_val[i] = 0; }
  for (size_t pass = 0; pass < 4; pass++) {
    memset(s->use_cnt, 0, nv * sizeof(uint16_t));
    cs_count(s, root, 96);
    uint64_t prev = s->contractions;
    root = cs_shrink(s, root, 96);
    if (s->contractions == prev) break;
  }
  uint64_t vs = 0;
  for (size_t i = 0; i < nv; i++) vs += s->const_val[i];
  return ((uint64_t)s->n_cps * 31ULL) ^ (s->contractions * 0x9e3779b97f4a7c15ULL) ^ vs ^ (uint64_t)root;
}

int main(void) {
  CpsShrink *cs = (CpsShrink *)calloc(1, sizeof(CpsShrink));
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t round = 0; round < 4800; round++) {
    uint64_t h = cs_run(cs, 0x290c050000000290ULL + (uint64_t)round * 0x517cc1b727220a95ULL);
    checksum = (checksum ^ h) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0139_cps_beta_shrink checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(cs);
  return 0;
}
